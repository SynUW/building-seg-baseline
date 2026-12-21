"""PyTorch dataset over the prepared tile layout."""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from bseg.imio import read_png_mask, read_png_rgb

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)  # ImageNet statistics
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def augment(img, mask, rng):
    """Random dihedral transform (8 flips/rotations), valid for nadir aerial imagery."""
    k = rng.integers(4)
    img, mask = np.rot90(img, k), np.rot90(mask, k)
    if rng.random() < 0.5:
        img, mask = img[:, ::-1], mask[:, ::-1]
    return img, mask


class TileDataset(Dataset):
    def __init__(self, tile_root, dataset, split, train=False):
        self.dir = Path(tile_root) / dataset / split
        self.names = sorted(p.stem for p in (self.dir / "img").glob("*.png"))
        if not self.names:
            raise FileNotFoundError(f"no tiles in {self.dir}; run bseg.prepare first")
        self.train = train
        self.rng = np.random.default_rng()

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        name = self.names[i]
        img = read_png_rgb(self.dir / "img" / f"{name}.png")
        mask = read_png_mask(self.dir / "mask" / f"{name}.png")
        if self.train:
            img, mask = augment(img, mask, self.rng)
        img = (img.astype(np.float32) / 255.0 - MEAN) / STD
        img = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))
        mask = torch.from_numpy(np.ascontiguousarray(mask)).long()
        return img, mask, name


def worker_init(worker_id):
    # independent augmentation streams per worker and per epoch
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng(info.seed % 2**32)
