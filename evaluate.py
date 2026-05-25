"""evaluate.py — Model evaluation.  Edit CONFIG then run: python evaluate.py"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from tqdm import tqdm

from data_loader import build_transforms, FaceFolderDataset, EMOTION_CLASSES
from model import get_model


# ===========================================================================
# ✏️  CONFIG — edit these values, then just run:  python evaluate.py
# ===========================================================================

CONFIG = dict(
    data_root   = "archive",               # folder with train/ and test/
    weights     = "checkpoints/best.pt",   # trained checkpoint to evaluate
    output_dir  = "outputs",               # where confusion matrix PNG is saved
    batch_size  = 64,
    num_workers = 4,                        # set 0 on Windows if errors
)

# ===========================================================================


def evaluate() -> dict:
    cfg    = CONFIG
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")

    ckpt       = torch.load(cfg["weights"], map_location=device)
    model_name = ckpt.get("model_name", "efficientnet_b0")
    classes    = ckpt.get("classes",    EMOTION_CLASSES)
    img_size   = ckpt.get("img_size",   224)

    print(f"[checkpoint] epoch={ckpt.get('epoch')}  val_acc={ckpt.get('val_acc', '?'):.4f}")

    model = get_model(model_name, num_classes=len(classes), pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    test_ds = FaceFolderDataset(
        Path(cfg["data_root"]) / "test",
        transform=build_transforms("test", img_size),
        classes=classes,
    )
    loader = DataLoader(
        test_ds,
        batch_size=cfg["batch_size"],
        num_workers=cfg["num_workers"],
        pin_memory=True,
    )

    all_preds, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in tqdm(loader, desc="evaluating"):
            preds = model(imgs.to(device)).argmax(dim=1).cpu()
            all_preds.append(preds)
            all_labels.append(labels)

    y_pred = torch.cat(all_preds).numpy()
    y_true = torch.cat(all_labels).numpy()

    acc = (y_pred == y_true).mean()
    print(f"\n{'='*60}")
    print(classification_report(y_true, y_pred, target_names=classes, digits=4))
    print(f"Overall accuracy: {acc:.4f}")

    cm = confusion_matrix(y_true, y_pred)
    _plot_confusion_matrix(cm, classes, cfg["output_dir"])

    return {"accuracy": float(acc), "confusion_matrix": cm.tolist()}


def _plot_confusion_matrix(cm: np.ndarray, classes: list[str], output_dir: str) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for ax, data, fmt, title in zip(
        axes,
        [cm,     cm_norm],
        ["d",    ".2f"],
        ["Confusion Matrix (counts)", "Confusion Matrix (normalised)"],
    ):
        sns.heatmap(
            data, annot=True, fmt=fmt, cmap="Blues",
            xticklabels=classes, yticklabels=classes, ax=ax,
        )
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_ylabel("True label")
        ax.set_xlabel("Predicted label")

    plt.tight_layout()
    save_path = out / "confusion_matrix.png"
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"[saved] {save_path}")


if __name__ == "__main__":
    evaluate()
