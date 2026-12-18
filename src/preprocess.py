"""
preprocess.py
-------------
Image loading and augmentation utilities used by extract_landmarks.py.
"""

import cv2
import numpy as np


def load_and_resize(image_path: str, target_size: tuple = (256, 256)):
    """Load an image from disk, convert BGR→RGB, and resize."""
    img = cv2.imread(image_path)
    if img is None:
        return None
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return cv2.resize(img_rgb, target_size)


def normalize_pixels(image: np.ndarray) -> np.ndarray:
    """Normalise pixel values to [0, 1]."""
    return image.astype(np.float32) / 255.0


def rotate_image(image: np.ndarray, angle: float) -> np.ndarray:
    """Rotate an image by `angle` degrees around its centre."""
    h, w = image.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def adjust_brightness(image: np.ndarray, factor: float) -> np.ndarray:
    """Scale pixel brightness by `factor` (>1 brighter, <1 darker)."""
    return np.clip(image.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def adjust_contrast(image: np.ndarray, factor: float) -> np.ndarray:
    """Adjust contrast: factor>1 increases contrast, <1 decreases it."""
    mean = np.mean(image, axis=(0, 1), keepdims=True)
    out  = (image.astype(np.float32) - mean) * factor + mean
    return np.clip(out, 0, 255).astype(np.uint8)


def flip_image(image: np.ndarray, horizontal: bool = True) -> np.ndarray:
    """Flip the image horizontally (default) or vertically."""
    return cv2.flip(image, 1 if horizontal else 0)


def add_gaussian_noise(image: np.ndarray, sigma: float = 8.0) -> np.ndarray:
    """Add zero-mean Gaussian noise to simulate sensor noise."""
    noise = np.random.normal(0, sigma, image.shape).astype(np.float32)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def random_crop_pad(image: np.ndarray, max_shift: int = 15) -> np.ndarray:
    """Randomly shift the image (crop one side, pad the other)."""
    h, w = image.shape[:2]
    dx = np.random.randint(-max_shift, max_shift)
    dy = np.random.randint(-max_shift, max_shift)
    M  = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def augment_image(image: np.ndarray) -> np.ndarray:
    """
    Apply a random combination of augmentations:
      • Horizontal flip          (50 % chance)
      • Rotation ± 20°           (always)
      • Brightness ×[0.75, 1.30] (always)
      • Contrast ×[0.85, 1.20]   (70 % chance)
      • Gaussian noise σ∈[0, 12] (60 % chance)
      • Random crop/shift ±15px  (50 % chance)
    """
    out = image.copy()

    if np.random.rand() > 0.5:
        out = flip_image(out, horizontal=True)

    angle = np.random.uniform(-20, 20)
    out   = rotate_image(out, angle)

    out = adjust_brightness(out, np.random.uniform(0.75, 1.30))

    if np.random.rand() > 0.30:
        out = adjust_contrast(out, np.random.uniform(0.85, 1.20))

    if np.random.rand() > 0.40:
        out = add_gaussian_noise(out, sigma=np.random.uniform(0, 12))

    if np.random.rand() > 0.50:
        out = random_crop_pad(out, max_shift=15)

    return out
