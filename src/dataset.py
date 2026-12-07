import glob

import numpy as np
import torch
from monai.transforms import Compose, Resize, ToTensor
from torch.utils.data import Dataset, random_split


class PancreasScanLoader(Dataset):
    """CT volumes + pancreas masks stored as .npy files, shape (H, W, D)."""

    def __init__(self, img_folder, mask_folder, spatial_size=(32, 128, 128)):
        self.img_paths = sorted(glob.glob(f"{img_folder}/*.npy"))
        self.mask_paths = sorted(glob.glob(f"{mask_folder}/*.npy"))
        if len(self.img_paths) != len(self.mask_paths):
            raise ValueError(f"{len(self.img_paths)} images but {len(self.mask_paths)} masks")

        # (depth, height, width)
        self.volume_transform = Compose([Resize(spatial_size=spatial_size), ToTensor()])
        # nearest so the mask stays binary after resizing
        self.seg_transform = Compose([Resize(spatial_size=spatial_size, mode="nearest-exact"), ToTensor()])

    def __len__(self):
        return len(self.img_paths)

    @staticmethod
    def apply_minmax(arr):
        low, high = arr.min(), arr.max()
        return (arr - low) / (high - low + 1e-8)

    def __getitem__(self, index):
        # (H, W, D) -> (D, H, W)
        vol_np = np.load(self.img_paths[index]).transpose(2, 0, 1).astype(np.float32)
        mask_np = np.load(self.mask_paths[index]).transpose(2, 0, 1).astype(np.float32)

        vol_np = self.apply_minmax(vol_np)

        # add channel dim -> (C, D, H, W)
        vol_np = np.expand_dims(vol_np, axis=0)
        mask_np = np.expand_dims(mask_np, axis=0)

        return self.volume_transform(vol_np), self.seg_transform(mask_np)


def split_dataset(dataset, test_frac=0.15, val_frac=0.20, seed=42):
    """15% test, then 20% of the rest for validation (same split as the notebook)."""
    gen = torch.Generator().manual_seed(seed)
    n = len(dataset)
    num_test = int(test_frac * n)
    remaining = n - num_test
    num_val = int(val_frac * remaining)
    train_val, test = random_split(dataset, [remaining, num_test], generator=gen)
    train, val = random_split(train_val, [remaining - num_val, num_val], generator=gen)
    return train, val, test
