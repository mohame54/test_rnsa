import os
import cv2
import pydicom
import numpy as np
from typing import Tuple, Dict
from pathlib import Path


def apply_dicom_windowing(img: np.ndarray, window_center: float, window_width: float) -> np.ndarray:
    img_min = window_center - window_width // 2
    img_max = window_center + window_width // 2
    img = np.clip(img, img_min, img_max)
    img = (img - img_min) / (img_max - img_min + 1e-7)
    return img.astype(np.float32)  # Return as float32 in [0, 1]


def get_windowing_params(modality: str) -> Tuple[float, float]:
    windows = {
        'CT': (40, 80),
        'CTA': (50, 350),
        'MRA': (600, 1200),
        'MRI': (40, 80),
    }
    return windows.get(modality, (40, 80))


def get_metadata_from_series_id(series_id, df):
    sub_df = df[df['SeriesInstanceUID'] == series_id]
    names = ["modality", "sex", "age"]
    var_names = ["Modality", "PatientSex", "PatientAge"]
    vars_vals = [
        sub_df[name].iloc[0]  # Fixed: use sub_df instead of df
        for name in var_names
    ]
    return dict(zip(names, vars_vals))

def process_dicom_series(
    series_path: str,
    df, 
    num_slices: int = 64, 
    image_size: int = 224, 
    use_windowing: bool = True) -> Tuple[np.ndarray, Dict]:
    series_path = Path(series_path)
    series_id = os.path.basename(series_path)
    
    # Find all DICOM files
    all_filepaths = []
    for root, _, files in os.walk(series_path):
        for file in files:
            if file.endswith('.dcm') or file.endswith('.DCM'):
                all_filepaths.append(os.path.join(root, file))
    all_filepaths.sort()
    
    if len(all_filepaths) == 0:
       return None, None
        
    # Process DICOM files
    slices = []
    metadata = get_metadata_from_series_id(series_id, df)
    
    for i, filepath in enumerate(all_filepaths):
        if i >= num_slices:
            break
        try:
            ds = pydicom.dcmread(filepath, force=True)
            
            # Check if pixel data exists
            if not hasattr(ds, 'pixel_array'):
                print(f"No pixel data in {filepath}")
                continue
                
            img = ds.pixel_array.astype(np.float32)
            
            # Handle multi-frame or color images
            if img.ndim == 3:
                if img.shape[-1] == 3:  # RGB image
                    img = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
                elif img.shape[0] == 3:  # Channel-first RGB
                    img = cv2.cvtColor(img.transpose(1, 2, 0).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
                else:
                    # Multi-frame, take first frame
                    img = img[0] if img.shape[0] < img.shape[2] else img[:, :, 0]
            elif img.ndim > 3:
                # Handle 4D+ data by taking first slice/frame
                img = img[0, 0] if img.ndim == 4 else img.flatten()[:img.shape[-2]*img.shape[-1]].reshape(img.shape[-2:])
                
            # Apply rescale if available
            if hasattr(ds, 'RescaleSlope') and hasattr(ds, 'RescaleIntercept'):
                slope = float(ds.RescaleSlope) if ds.RescaleSlope != '' else 1.0
                intercept = float(ds.RescaleIntercept) if ds.RescaleIntercept != '' else 0.0
                img = img * slope + intercept
            
            # Apply windowing or normalization
            if use_windowing:
                window_center, window_width = get_windowing_params(metadata['modality'])
                # Override with DICOM window values if available
                if hasattr(ds, 'WindowCenter') and hasattr(ds, 'WindowWidth'):
                    try:
                        wc = ds.WindowCenter
                        ww = ds.WindowWidth
                        # Handle multiple window values (take first)
                        if isinstance(wc, (list, tuple)):
                            wc = wc[0]
                        if isinstance(ww, (list, tuple)):
                            ww = ww[0]
                        window_center, window_width = float(wc), float(ww)
                    except (ValueError, TypeError):
                        pass  # Use default values
                
                img = apply_dicom_windowing(img, window_center, window_width)
            else:
                img_min, img_max = np.percentile(img, [1, 99])
                if img_max > img_min:
                    img = np.clip((img - img_min) / (img_max - img_min), 0, 1).astype(np.float32)
                else:
                    img = np.zeros_like(img, dtype=np.float32)
            
            # Resize image - ALWAYS resize to target size
            if img.shape != (image_size, image_size):
                img = cv2.resize(img, (image_size, image_size), interpolation=cv2.INTER_AREA)
            
            slices.append(img)
            
        except Exception as e:
            print(f"Error processing {filepath}: {e}")
            continue
    
    # Handle slice sampling
    if len(slices) == 0:
        print("Warning: No valid slices found!")
        volume = np.zeros((num_slices, image_size, image_size), dtype=np.float32)
    else:
        volume = np.array(slices, dtype=np.float32)
        print(f"Original volume shape: {volume.shape}")
        
        if len(slices) > num_slices:
            # Sample slices evenly
            indices = np.linspace(0, len(slices) - 1, num_slices).astype(int)
            volume = volume[indices]
        elif len(slices) < num_slices:
            # Pad with edge values (repeat last slice)
            pad_size = num_slices - len(slices)
            volume = np.pad(volume, ((0, pad_size), (0, 0), (0, 0)), mode='edge')
    
    return volume, metadata
