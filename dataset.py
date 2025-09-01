import os
import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import tqdm
import albumentations as A
from sklearn.model_selection import train_test_split,  KFold
import warnings
warnings.filterwarnings("ignore")

from data.dicom import process_dicom_series
from data.image_sharpeninig import enhance_brain_dicom_series


ID_COL = 'SeriesInstanceUID'

LABEL_COLS = [
    'Left Infraclinoid Internal Carotid Artery',
    'Right Infraclinoid Internal Carotid Artery',
    'Left Supraclinoid Internal Carotid Artery',
    'Right Supraclinoid Internal Carotid Artery',
    'Left Middle Cerebral Artery',
    'Right Middle Cerebral Artery',
    'Anterior Communicating Artery',
    'Left Anterior Cerebral Artery',
    'Right Anterior Cerebral Artery',
    'Left Posterior Communicating Artery',
    'Right Posterior Communicating Artery',
    'Basilar Tip',
    'Other Posterior Circulation',
    'Aneurysm Present',
]

def process_save_brain_ct_series(
    to_save_dir: str,
    root_dir: str,
    data_df: pd.DataFrame,
    num_slices: int = 64,
    image_size: int = 224,
    use_windowing: bool = True,
    series_col: str = 'SeriesInstanceUID'
):
    os.makedirs(to_save_dir, exist_ok=True)
    for _, row in tqdm.tqdm(data_df.iterrows(), desc=f"prcoessing and saving brain ct series with: {num_slices} slices and {image_size} image size"):
        series_id = row[series_col]
        series_path = os.path.join(root_dir, series_id)
        if not os.path.exists(series_path):
            raise FileNotFoundError(f"Series path not found: {series_path}")
        
        volume, metadata = process_dicom_series(series_path, num_slices, image_size, use_windowing)
        if len(volume) < num_slices:
            volume = np.concatenate([volume, np.zeros((num_slices - len(volume), image_size, image_size))])
        data = {
            "volume":volume,
            "metadata":metadata
        }
        save_path = os.path.join(to_save_dir, f"{series_id}.npz")
        np.savez(save_path, **data)
        
    

class RNSADataset(Dataset):
    def __init__(
        self,
        data_df: pd.DataFrame,
        root_dir: str,
        mode: str = 'train',
        use_windowing: bool = True,
        enhance_images: bool = False,
        denoise_method: str = 'nlm',
        apply_sharpening: bool = True,
        enhance_contrast: bool = True,
        augmentations: Optional[A.Compose] = None,
        series_col: str = ID_COL,

    ):
     
        self.data_df = data_df.reset_index(drop=True)
        self.root_dir = Path(root_dir)
        self.mode = mode
        self.use_windowing = use_windowing
        self.enhance_images = enhance_images
        self.denoise_method = denoise_method
        self.apply_sharpening = apply_sharpening
        self.enhance_contrast = enhance_contrast
        self.augmentations = augmentations
        self.series_col = series_col
      
    
    def __len__(self) -> int:
        return len(self.data_df)
    
    def _get_series_path(self, series_id: str) -> Path:
        """Get the path to a DICOM series folder"""
        return self.root_dir / f"{series_id}.npz"
    
    def _process_metadata(self, metadata):
        conditional_features = []
        if metadata:
            # Encode modality
            modality_map = {'CT': 0, 'CTA': 1, 'MRA': 2, 'MRI': 3}
            modality_encoded = modality_map.get(metadata.get('modality', 'CT'), 0)
            conditional_features.append(modality_encoded)
            
            # Encode sex
            sex_encoded = 1 if metadata.get('sex', 'M') == 'F' else 0
            conditional_features.append(sex_encoded)
            
            # Normalize age
            age = metadata.get('age', 50)
            if isinstance(age, str):
                age = int(age.replace('Y', '')) if 'Y' in age else 50
            age_normalized = min(age / 100.0, 1.0)  # Normalize to [0, 1]
            conditional_features.append(age_normalized)
        else:
            conditional_features = [0, 0, 0.5]  # Default values
        
        return  torch.tensor(conditional_features, dtype=torch.float32)

    def set_default_metadata(self, meta):
        self.default_metadata = meta
    
    def _process_volume(self, series_id: str) -> Tuple[np.ndarray, Dict]:
        """Process a DICOM series and return volume and metadata"""
        series_path = self._get_series_path(series_id)
        
        if not series_path.exists():
            raise FileNotFoundError(f"Series path not found: {series_path}")
        data = np.load(series_path)
        volume, metadata = data['volume'], data['metadata']
        if self.enhance_images:
            volume = enhance_brain_dicom_series(
                volume,
                denoise_method=self.denoise_method,
                apply_sharpening=self.apply_sharpening,
                enhance_contrast=self.enhance_contrast
            )
        
        # Ensure volume is in correct format [C, D, H, W] where C=1 for grayscale
        if volume.ndim == 3:
            volume = volume[np.newaxis, ...]  # Add channel dimension
        
        return volume.astype(np.float32), metadata
    
    def _apply_augmentations(self, volume: np.ndarray) -> np.ndarray:
        """Apply augmentations to volume"""
        if self.augmentations is None or self.mode != 'train':
            return volume
        
        # Apply augmentations slice by slice
        augmented_slices = []
        for i in range(volume.shape[1]):  # Iterate over depth dimension
            slice_2d = volume[0, i]  # Remove channel dim for augmentation
            
            # Ensure slice is in uint8 format for some augmentations
            if slice_2d.max() <= 1.0:
                slice_uint8 = (slice_2d * 255).astype(np.uint8)
            else:
                slice_uint8 = slice_2d.astype(np.uint8)
            
            # Apply augmentations
            augmented = self.augmentations(image=slice_uint8)['image']
            
            # Convert back to float32 and normalize
            if isinstance(augmented, torch.Tensor):
                augmented = augmented.numpy()
            
            if augmented.max() > 1.0:
                augmented = augmented.astype(np.float32) / 255.0
            else:
                augmented = augmented.astype(np.float32)
            
            augmented_slices.append(augmented)
        
        return np.stack(augmented_slices, axis=0)[np.newaxis, ...]  # Add channel dim back
    
    def _prepare_labels(self, row):
        return [row[col_id] for col_id in LABEL_COLS]
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.data_df.iloc[idx]
        series_id = row[self.series_col]
        label = self._prepare_labels(row)
        volume, metadata = self._process_volume(series_id)
        
        # Check cache first
        if not len(metadata):
            metadata = self.default_metadata
        
        # Apply augmentations
        volume = self._apply_augmentations(volume)
        
        # Convert to tensor
        volume_tensor = torch.from_numpy(volume)  # Shape: [1, D, H, W]
        label_tensor = torch.tensor(label, dtype=torch.float32)  # Float for multilabel
        conditional_tensor = self._process_metadata(metadata)
        
        return {
            'pixel_values': volume_tensor,
            'labels': label_tensor,
            'conditional': conditional_tensor,
        }


def get_augmentations(mode: str = 'train') -> Optional[A.Compose]:
    """Get augmentation pipeline for different modes"""
    if mode == 'train':
        return A.Compose([
            A.RandomRotate90(p=0.3),
            A.Flip(p=0.3),
            A.RandomBrightnessContrast(
                brightness_limit=0.1,
                contrast_limit=0.1,
                p=0.3
            ),
            A.GaussNoise(var_limit=(0, 0.01), p=0.2),
            A.GaussianBlur(blur_limit=(1, 3), p=0.2),
            A.ElasticTransform(
                alpha=50,
                sigma=5,
                p=0.2
            ),
            A.ShiftScaleRotate(
                shift_limit=0.05,
                scale_limit=0.05,
                rotate_limit=5,
                p=0.3
            ),
            A.Normalize(mean=[0.485], std=[0.229]),  # ImageNet normalization for grayscale
        ])
    else:
        return A.Compose([
            A.Normalize(mean=[0.485], std=[0.229]),
        ])


def create_data_splits(
    df: pd.DataFrame,
    test_size: float = 0.1,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create train/val/test splits"""
    
    train_df, test_df = train_test_split(
        df, 
        test_size=test_size, 
        random_state=random_state
    )
        
    return train_df, test_df


def create_cross_validation_splits(
    df: pd.DataFrame,
    n_splits: int = 5,
    random_state: int = 42
) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
    """Create cross-validation splits for multilabel data"""
    
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits = []
    
    for train_idx, val_idx in kf.split(df):
        train_df = df.iloc[train_idx].reset_index(drop=True)
        val_df = df.iloc[val_idx].reset_index(drop=True)
        splits.append((train_df, val_df))
    
    print(f"Created {n_splits}-fold cross-validation splits for multilabel data")
    return splits


def create_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    root_dir: str,
    batch_size: int = 128,
    num_workers: int = 2,
    enhance_images: bool = False,
    aug=False,
    **dataset_kwargs
) -> Dict[str, DataLoader]:
    """Create train/val/test dataloaders"""
    
    # Get augmentations
    train_augs = None
    val_augs = None
    if aug:
       train_augs = get_augmentations('train')
       val_augs = get_augmentations('val')
    
    # Create datasets
    train_dataset = RNSADataset(
        train_df,
        root_dir,
        mode='train',
        enhance_images=enhance_images,
        augmentations=train_augs,
        **dataset_kwargs
    )
    
    val_dataset = RNSADataset(
        val_df,
        root_dir,
        mode='val',
        enhance_images=enhance_images,
        augmentations=val_augs,
        **dataset_kwargs
    )
    
    # Create dataloaders
    dataloaders = {
        'train': DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True
        ),
        'val': DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=False
        )
    }
    return dataloaders
