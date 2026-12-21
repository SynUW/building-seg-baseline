"""Image IO helpers shared by preparation, training and evaluation."""
from pathlib import Path

import cv2
import numpy as np

IGNORE = 255  # mask value for padded pixels, excluded from loss and metrics


def read_image(path):
    """Read an RGB/label raster as HxW or HxWxC uint8 (RGB order)."""
    path = str(path)
    arr = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if arr is None:  # fall back for TIFF codecs OpenCV lacks
        try:
            import rasterio
            with rasterio.open(path) as src:
                arr = src.read()
            arr = arr[0] if arr.shape[0] == 1 else np.transpose(arr, (1, 2, 0))
        except Exception:
            import tifffile
            arr = tifffile.imread(path)
        return np.ascontiguousarray(arr)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        arr = cv2.cvtColor(arr[..., :3], cv2.COLOR_BGR2RGB)
    return arr


def to_binary_mask(lbl):
    """Any building label raster (0/1, 0/255, RGB) -> uint8 {0,1}."""
    if lbl.ndim == 3:
        lbl = lbl.max(axis=2)
    return (lbl > (127 if lbl.max() > 1 else 0)).astype(np.uint8)


def write_png(path, arr):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    ok = cv2.imwrite(str(path), arr)
    if not ok:
        raise IOError(f"failed to write {path}")


def read_png_rgb(path):
    arr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if arr is None:
        raise IOError(f"failed to read {path}")
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)


def read_png_mask(path):
    arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise IOError(f"failed to read {path}")
    return arr
