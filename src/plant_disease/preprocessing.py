"""
Agri Nexa AI — Plant Leaf Image Preprocessing & Integrity Safeguards
====================================================================
Handles OpenCV decoding, BGR->RGB normalization, resizing to 224x224, and
defensive validation against corrupt, blank, empty, or oversized images.
"""

from pathlib import Path
from typing import Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageStat, UnidentifiedImageError

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB


def validate_image_bytes(image_bytes: bytes, filename: str = "upload.jpg") -> np.ndarray:
    """
    Validate raw uploaded bytes safely in memory without writing permanent uploads.
    Returns an RGB uint8 NumPy array ready for preprocessing.
    """
    if not image_bytes or len(image_bytes) == 0:
        raise ValueError("Uploaded image file is empty (0 bytes).")
    if len(image_bytes) > MAX_FILE_SIZE_BYTES:
        raise ValueError("Image exceeds maximum allowed upload size of 10 MB.")

    suffix = Path(filename).suffix.lower()
    if suffix and suffix not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported image extension '{suffix}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}")

    np_buf = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(np_buf, cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        raise ValueError("Unable to decode image file. The file may be corrupted or invalid.")

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    if h < 16 or w < 16:
        raise ValueError(f"Image dimensions too small ({w}x{h}). Minimum required size is 16x16 pixels.")

    # Check if image is completely flat/blank (single solid color)
    pil_img = Image.fromarray(rgb)
    stat = ImageStat.Stat(pil_img)
    if max(stat.stddev) < 1.5:
        raise ValueError("Uploaded image appears uniform/blank with no discernible leaf structure.")

    return rgb


def validate_image_file(image_path: Union[str, Path]) -> Path:
    """Verify an image path on disk before prediction."""
    p = Path(image_path)
    if not p.exists() or not p.is_file():
        raise FileNotFoundError(f"Image file does not exist: {p}")
    with open(p, "rb") as f:
        validate_image_bytes(f.read(), p.name)
    return p


def preprocess_rgb_array(
    rgb_array: np.ndarray,
    target_size: Tuple[int, int] = (224, 224),
    normalize: bool = True,
) -> np.ndarray:
    """Resize RGB image to target_size (224x224) and optionally normalize to [0.0, 1.0]."""
    resized = cv2.resize(rgb_array, target_size, interpolation=cv2.INTER_AREA)
    if normalize:
        return resized.astype(np.float32) / 255.0
    return resized.astype(np.uint8)


def load_and_preprocess_image(
    image_path: Union[str, Path],
    target_size: Tuple[int, int] = (224, 224),
    normalize: bool = True,
) -> np.ndarray:
    """Load and validate an image from disk and preprocess for MobileNetV2."""
    p = validate_image_file(image_path)
    bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if bgr is None:
        raise UnidentifiedImageError(f"OpenCV failed to decode: {p}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return preprocess_rgb_array(rgb, target_size=target_size, normalize=normalize)
