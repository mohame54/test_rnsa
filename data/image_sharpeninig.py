import cv2
import numpy as np
from typing import Optional, Tuple


def apply_non_local_means_denoising(image: np.ndarray, h: float = 10, 
                                   template_window_size: int = 7, 
                                   search_window_size: int = 21) -> np.ndarray:
    if len(image.shape) == 2:
        return cv2.fastNlMeansDenoising(image, None, h, template_window_size, search_window_size)
    else:
        return cv2.fastNlMeansDenoisingColored(image, None, h, h, template_window_size, search_window_size)


def apply_bilateral_filter(image: np.ndarray, d: int = 9, 
                          sigma_color: float = 75, sigma_space: float = 75) -> np.ndarray:
    return cv2.bilateralFilter(image, d, sigma_color, sigma_space)


def apply_adaptive_median_filter(image: np.ndarray, max_kernel_size: int = 7) -> np.ndarray:
    def adaptive_median_single(img, max_size):
        result = np.copy(img)
        rows, cols = img.shape
        
        for i in range(1, rows - 1):
            for j in range(1, cols - 1):
                kernel_size = 3
                while kernel_size <= max_size:
                    half_size = kernel_size // 2
                    
                    # Define window boundaries
                    row_min = max(0, i - half_size)
                    row_max = min(rows, i + half_size + 1)
                    col_min = max(0, j - half_size)
                    col_max = min(cols, j + half_size + 1)
                    
                    window = img[row_min:row_max, col_min:col_max]
                    
                    z_med = np.median(window)
                    z_min = np.min(window)
                    z_max = np.max(window)
                    
                    A1 = z_med - z_min
                    A2 = z_med - z_max
                    
                    if A1 > 0 and A2 < 0:
                        B1 = img[i, j] - z_min
                        B2 = img[i, j] - z_max
                        
                        if B1 > 0 and B2 < 0:
                            result[i, j] = img[i, j]
                        else:
                            result[i, j] = z_med
                        break
                    else:
                        kernel_size += 2
                        if kernel_size > max_size:
                            result[i, j] = z_med
        return result
    
    return adaptive_median_single(image, max_kernel_size)


def unsharp_mask(image: np.ndarray, kernel_size: Tuple[int, int] = (5, 5), 
                sigma: float = 1.0, amount: float = 1.0, threshold: int = 0) -> np.ndarray:
    image_float = image.astype(np.float64)
    
    # Create blurred version
    blurred = cv2.GaussianBlur(image_float, kernel_size, sigma)
    
    # Create sharpened image
    sharpened = image_float + amount * (image_float - blurred)
    
    # Clip values to valid range
    sharpened = np.clip(sharpened, 0, 255)
    
    # Apply threshold to avoid amplifying noise in low contrast areas
    if threshold > 0:
        low_contrast_mask = np.abs(image_float - blurred) < threshold
        sharpened[low_contrast_mask] = image_float[low_contrast_mask]
    
    return sharpened.astype(np.uint8)


def apply_laplacian_sharpening(image: np.ndarray, alpha: float = 0.2) -> np.ndarray:
    # Laplacian kernel for edge detection
    kernel = np.array([[0, -1, 0], 
                       [-1, 5, -1], 
                       [0, -1, 0]], dtype=np.float32)
    
    # Apply Laplacian
    laplacian = cv2.filter2D(image.astype(np.float32), -1, kernel)
    
    # Combine with original
    sharpened = (1 - alpha) * image.astype(np.float32) + alpha * laplacian
    
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def enhance_brain_contrast(image: np.ndarray, clip_limit: float = 2.0, 
                          tile_grid_size: Tuple[int, int] = (8, 8)) -> np.ndarray: 
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(image)


def enhance_brain_dicom_slice(image: np.ndarray, 
                             denoise_method: str = 'nlm',
                             apply_sharpening: bool = True,
                             enhance_contrast: bool = True) -> np.ndarray:
    # Ensure image is uint8
    if image.dtype != np.uint8:
        image = ((image - image.min()) / (image.max() - image.min()) * 255).astype(np.uint8)
    
    enhanced = image.copy()
    
    # Step 1: Noise reduction
    if denoise_method == 'nlm':
        enhanced = apply_non_local_means_denoising(enhanced, h=10, template_window_size=7, search_window_size=21)
    elif denoise_method == 'bilateral':
        enhanced = apply_bilateral_filter(enhanced, d=9, sigma_color=75, sigma_space=75)
    elif denoise_method == 'median':
        enhanced = cv2.medianBlur(enhanced, 5)
    elif denoise_method == 'adaptive_median':
        enhanced = apply_adaptive_median_filter(enhanced, max_kernel_size=7)
    
    # Step 2: Contrast enhancement
    if enhance_contrast:
        enhanced = enhance_brain_contrast(enhanced, clip_limit=2.0, tile_grid_size=(8, 8))
    
    # Step 3: Sharpening
    if apply_sharpening:
        enhanced = unsharp_mask(enhanced, kernel_size=(5, 5), sigma=1.0, amount=0.3, threshold=5)
    
    return enhanced


def enhance_brain_dicom_series(volume: np.ndarray, 
                              denoise_method: str = 'nlm',
                              apply_sharpening: bool = True,
                              enhance_contrast: bool = True,
                              progress_callback: Optional[callable] = None) -> np.ndarray:

    enhanced_volume = np.zeros_like(volume)
    num_slices = volume.shape[0]
    
    for i in range(num_slices):
        enhanced_volume[i] = enhance_brain_dicom_slice(
            volume[i], 
            denoise_method=denoise_method,
            apply_sharpening=apply_sharpening,
            enhance_contrast=enhance_contrast
        )
        
        if progress_callback:
            progress_callback(i + 1, num_slices)
    
    return enhanced_volume