"""build_cache.py — Pre-detect faces with MTCNN and save crops to disk.

Edit CONFIG then run:  python build_cache.py
"""

from __future__ import annotations

import shutil
from pathlib import Path

import torch
from facenet_pytorch import MTCNN
from PIL import Image
from tqdm import tqdm

# ===========================================================================
# ✏️  CONFIG — edit these values, then just run:  python build_cache.py
# ===========================================================================

CONFIG = dict(
    data_root    = "archive",       # original dataset root (train/ test/ inside)
    cache_dir    = "cache/faces",   # where cropped face images will be saved
    img_size     = 224,             # output face crop size (match IMG_SIZE in data_loader)
    margin       = 20,              # extra pixels around detected face bbox
    min_face_sz  = 20,              # MTCNN minimum face size in pixels
    thresholds   = (0.6, 0.7, 0.80),  # MTCNN P-Net / R-Net / O-Net thresholds
)

# ===========================================================================

def build_cache() -> None:
    cfg       = CONFIG
    data_root = Path(cfg["data_root"])
    cache_dir = Path(cfg["cache_dir"])
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")
    print(f"[source] {data_root}  →  [cache] {cache_dir}")

    mtcnn = MTCNN(
        image_size   = cfg["img_size"],
        margin       = cfg["margin"],
        min_face_size= cfg["min_face_sz"],
        thresholds   = list(cfg["thresholds"]),
        keep_all     = False,
        device       = device,
        post_process = False,
    )

    splits = sorted(d for d in data_root.iterdir() if d.is_dir())
    total_detected = total_copied = total_errors = 0

    for split_dir in splits:
        for cls_dir in sorted(d for d in split_dir.iterdir() if d.is_dir()):
            out_dir = cache_dir / split_dir.name / cls_dir.name
            out_dir.mkdir(parents=True, exist_ok=True)

            images = [
                p for p in cls_dir.iterdir()
                if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
            ]

            for img_path in tqdm(images, desc=f"{split_dir.name}/{cls_dir.name}", leave=False):
                dest = out_dir / img_path.name
                if dest.exists():
                    continue
                try:
                    img  = Image.open(img_path).convert("RGB")
                    face = mtcnn(img)           # Tensor (C, H, W) or None
                    if face is not None:
                        face_np = face.permute(1, 2, 0).clamp(0, 255).byte().numpy()
                        Image.fromarray(face_np).save(dest)
                        total_detected += 1
                    else:
                        # No face found — copy original so nothing is silently lost
                        shutil.copy2(img_path, dest)
                        total_copied += 1
                except Exception as exc:
                    print(f"  [warn] {img_path.name}: {exc}")
                    total_errors += 1

    print(
        f"\n✓ Cache built → {cache_dir}\n"
        f"  face crops saved  : {total_detected}\n"
        f"  originals copied  : {total_copied}  (no face detected)\n"
        f"  errors skipped    : {total_errors}\n"
    )


if __name__ == "__main__":
    build_cache()
