"""train.py — Full training pipeline.  Edit CONFIG then run: python train.py"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

from data_loader import EMOTION_CLASSES, get_loaders
from model import get_model


# ===========================================================================
# ✏️  CONFIG — edit these values, then just run:  python train.py
# ===========================================================================

CONFIG = dict(
    data_root       = "archive",          # folder with train/ and test/
    model           = "efficientnet_b0",  # "cnn" | "resnet18" | "efficientnet_b0"
    pretrained      = True,               # start from ImageNet weights
    epochs          = 50,
    batch_size      = 16,
    lr              = 1e-4,
    weight_decay    = 1e-4,
    patience        = 6,                  # early-stopping: stop after N epochs no improvement
    lr_patience     = 3,                  # ReduceLROnPlateau patience
    lr_factor       = 0.5,               # multiply LR by this on plateau
    img_size        = 224,
    num_workers     = 4,                  # set 0 on Windows if errors
    checkpoint_dir  = "checkpoints",      # best.pt saved here
    warmup_epochs   = 2,                  # freeze backbone for first N epochs (efficientnet only)
)

# ===========================================================================


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def compute_class_weights(loader, num_classes: int, device: torch.device) -> torch.Tensor:
    counts = torch.zeros(num_classes)
    for _, labels in loader:
        for lbl in labels:
            counts[lbl] += 1
    weights = counts.sum() / (num_classes * counts.clamp(min=1))
    return weights.to(device)


def run_epoch(
    model,
    loader,
    criterion,
    optimizer=None,
    scaler: GradScaler | None = None,
    device: torch.device = torch.device("cpu"),
    train: bool = True,
) -> tuple[float, float]:
    model.train(train)
    total_loss = correct = total = 0

    with torch.set_grad_enabled(train):
        for imgs, labels in tqdm(loader, desc="train" if train else "val  ", leave=False):
            imgs, labels = imgs.to(device), labels.to(device)

            with autocast(enabled=scaler is not None):
                logits = model(imgs)
                loss   = criterion(logits, labels)

            if train:
                optimizer.zero_grad()
                if scaler:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()

            total_loss += loss.item() * imgs.size(0)
            correct    += (logits.argmax(1) == labels).sum().item()
            total      += imgs.size(0)

    return total_loss / total, correct / total


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def train() -> None:
    cfg    = CONFIG
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")

    ckpt_dir = Path(cfg["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, _ = get_loaders(
        cfg["data_root"], cfg["batch_size"], cfg["img_size"], cfg["num_workers"]
    )

    model = get_model(cfg["model"], pretrained=cfg["pretrained"]).to(device)

    # Warm-up: freeze backbone
    if cfg["model"] == "efficientnet_b0" and hasattr(model, "freeze_backbone"):
        model.freeze_backbone()
        print(f"[warmup] backbone frozen for {cfg['warmup_epochs']} epoch(s)")

    class_weights = compute_class_weights(train_loader, len(EMOTION_CLASSES), device)
    print("[class weights]", dict(zip(EMOTION_CLASSES, class_weights.cpu().tolist())))

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg["lr"], weight_decay=cfg["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=cfg["lr_factor"],
        patience=cfg["lr_patience"], verbose=True,
    )
    scaler = GradScaler() if device.type == "cuda" else None

    best_val_loss = float("inf")
    no_improve    = 0
    history: list[dict] = []

    for epoch in range(1, cfg["epochs"] + 1):

        # Unfreeze backbone after warm-up
        if epoch == cfg["warmup_epochs"] + 1 and cfg["model"] == "efficientnet_b0":
            if hasattr(model, "unfreeze"):
                model.unfreeze()
            # Re-create optimizer so unfrozen params are included
            optimizer = torch.optim.Adam(
                model.parameters(),
                lr=cfg["lr"] * 0.1,
                weight_decay=cfg["weight_decay"],
            )
            print("[warmup] backbone unfrozen — lr reduced ×10")

        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer, scaler, device, train=True)
        va_loss, va_acc = run_epoch(model, val_loader,   criterion, None,      None,   device, train=False)
        elapsed = time.time() - t0

        scheduler.step(va_loss)
        print(
            f"Epoch {epoch:03d}/{cfg['epochs']}  "
            f"train_loss={tr_loss:.4f}  train_acc={tr_acc:.4f}  "
            f"val_loss={va_loss:.4f}  val_acc={va_acc:.4f}  "
            f"({elapsed:.1f}s)"
        )
        history.append(dict(epoch=epoch, tr_loss=tr_loss, tr_acc=tr_acc,
                            va_loss=va_loss, va_acc=va_acc))

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            no_improve    = 0
            torch.save(
                dict(
                    epoch      = epoch,
                    model_name = cfg["model"],
                    state_dict = model.state_dict(),
                    classes    = EMOTION_CLASSES,
                    img_size   = cfg["img_size"],
                    val_loss   = va_loss,
                    val_acc    = va_acc,
                ),
                ckpt_dir / "best.pt",
            )
            print(f"  ✓ saved best.pt  (val_loss={va_loss:.4f}  val_acc={va_acc:.4f})")
        else:
            no_improve += 1
            if no_improve >= cfg["patience"]:
                print(f"[early stop] no improvement for {cfg['patience']} epochs — stopping.")
                break

    print(f"\n✓ Training complete.  Best val_loss={best_val_loss:.4f}")

    # Save history CSV
    history_path = ckpt_dir / "history.csv"
    with open(history_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    print(f"[saved] {history_path}")


if __name__ == "__main__":
    train()
