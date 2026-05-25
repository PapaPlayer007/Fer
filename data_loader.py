"""data_loader.py — Dataset loading, augmentation, and DataLoader construction."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


# ===========================================================================
# ✏️  CONFIG — edit these values, then run this file or import get_loaders()
# ===========================================================================

DATA_ROOT   = "archive"   # root folder containing train/ and test/ sub-folders
BATCH_SIZE  = 16
IMG_SIZE    = 224         # input resolution (224 for EfficientNet-B0 / ResNet-18)
NUM_WORKERS = 4           # set 0 on Windows if you get multiprocessing errors

# ===========================================================================

EMOTION_CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
IMAGENET_MEAN   = [0.485, 0.456, 0.406]
IMAGENET_STD    = [0.229, 0.224, 0.225]


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class FaceFolderDataset(Dataset):
    """Reads labelled images from a folder-per-class directory structure.

    Expected layout::

        root/
            angry/   *.jpg | *.png
            happy/   *.jpg | *.png
            ...
    """

    _EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def __init__(
        self,
        root: str | Path,
        transform: Optional[Callable] = None,
        classes: list[str] = EMOTION_CLASSES,
    ) -> None:
        self.root         = Path(root)
        self.transform    = transform
        self.classes      = classes
        self.class_to_idx = {c: i for i, c in enumerate(classes)}
        self.samples: list[Tuple[Path, int]] = []
        self._scan()

    def _scan(self) -> None:
        for cls in self.classes:
            cls_dir = self.root / cls
            if not cls_dir.is_dir():
                continue
            label = self.class_to_idx[cls]
            for p in cls_dir.iterdir():
                if p.suffix.lower() in self._EXTENSIONS:
                    self.samples.append((p, label))
        if not self.samples:
            raise RuntimeError(f"No images found under {self.root}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label

    def class_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {c: 0 for c in self.classes}
        for _, label in self.samples:
            counts[self.classes[label]] += 1
        return counts


# ---------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------

def build_transforms(split: str = "train", img_size: int = IMG_SIZE) -> transforms.Compose:
    """Augmented pipeline for training; clean pipeline for val/test."""
    if split == "train":
        return transforms.Compose([
            transforms.Resize((img_size + 16, img_size + 16)),
            transforms.RandomCrop(img_size),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            transforms.RandomErasing(p=0.3, scale=(0.02, 0.15)),
        ])
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def get_loaders(
    data_root:   str | Path = DATA_ROOT,
    batch_size:  int        = BATCH_SIZE,
    img_size:    int        = IMG_SIZE,
    num_workers: int        = NUM_WORKERS,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Return (train_loader, val_loader, test_loader)."""
    root     = Path(data_root)
    train_ds = FaceFolderDataset(root / "train", build_transforms("train", img_size))
    val_ds   = FaceFolderDataset(root / "test",  build_transforms("val",   img_size))
    test_ds  = FaceFolderDataset(root / "test",  build_transforms("test",  img_size))

    kw = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=True)
    return (
        DataLoader(train_ds, shuffle=True,  **kw),
        DataLoader(val_ds,   shuffle=False, **kw),
        DataLoader(test_ds,  shuffle=False, **kw),
    )


# ---------------------------------------------------------------------------
# Quick smoke-test — run this file directly to verify paths + class counts
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    train_loader, val_loader, test_loader = get_loaders()
    ds = train_loader.dataset
    print("Classes       :", ds.classes)
    print("Class counts  :", ds.class_counts())
    print("Train batches :", len(train_loader))
    print("Val   batches :", len(val_loader))
    imgs, labels = next(iter(train_loader))
    print("Batch shape   :", imgs.shape, "| dtype:", imgs.dtype)
    print("✓ data_loader OK")
