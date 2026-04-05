"""Evaluation: metrics, confusion matrix, training curves, AUC-ROC.

Loads a trained model checkpoint, runs it on the held-out test set,
and produces classification metrics plus visualizations used in the report.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    precision_recall_fscore_support, accuracy_score,
)
from tqdm import tqdm

from src.config import (
    DEVICE, CLASS_NAMES, NUM_CLASSES, MODEL_DIR, FIGURE_DIR, LOG_DIR,
)
from src.dataset import get_dataloaders
from src.models.baseline import build_baseline_model
from src.models.improved import build_improved_model


@torch.no_grad()
def get_predictions(model, loader, device):
    """Run model on a dataloader and collect ground-truth labels, predicted
    classes, and softmax probabilities for every sample.

    Returns:
        Tuple of (y_true, y_pred, y_prob) as numpy arrays.
        y_prob has shape (N, NUM_CLASSES) — needed for AUC-ROC calculation.
    """
    model.eval()
    all_labels = []
    all_preds = []
    all_probs = []

    for images, labels in tqdm(loader, desc="Evaluating"):
        images = images.to(device)
        outputs = model(images)
        # Convert raw logits to probabilities for AUC computation
        probs = torch.softmax(outputs, dim=1)

        all_labels.append(labels.numpy())
        all_preds.append(outputs.argmax(dim=1).cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    return (
        np.concatenate(all_labels),
        np.concatenate(all_preds),
        np.concatenate(all_probs),
    )


def plot_confusion_matrix(y_true, y_pred, model_name: str):
    """Plot and save a heatmap confusion matrix showing per-class performance."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix — {model_name}")
    plt.tight_layout()

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / f"{model_name}_confusion_matrix.png", dpi=150)
    plt.close(fig)


def plot_training_curves(model_name: str):
    """Plot training/validation loss and accuracy from saved history."""
    history_path = LOG_DIR / f"{model_name}_history.json"
    if not history_path.exists():
        print(f"No training history found at {history_path}")
        return

    with open(history_path) as f:
        history = json.load(f)

    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Loss
    ax1.plot(epochs, history["train_loss"], label="Train")
    ax1.plot(epochs, history["val_loss"], label="Validation")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title(f"{model_name} — Loss")
    ax1.legend()

    # Accuracy
    ax2.plot(epochs, history["train_acc"], label="Train")
    ax2.plot(epochs, history["val_acc"], label="Validation")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title(f"{model_name} — Accuracy")
    ax2.legend()

    plt.tight_layout()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / f"{model_name}_training_curves.png", dpi=150)
    plt.close(fig)


def evaluate_model(model_name: str):
    """Full evaluation pipeline for a trained model.

    Loads the best checkpoint, runs inference on the test split, prints
    a full classification report, and generates confusion matrix + training
    curve figures for the report.
    """
    print(f"\n{'='*60}")
    print(f"Evaluating: {model_name}")
    print(f"{'='*60}")

    # Build model architecture (no pretrained weights — we load our own checkpoint)
    if model_name == "baseline":
        model = build_baseline_model(pretrained=False)
    else:
        model = build_improved_model(pretrained=False)

    weights_path = MODEL_DIR / f"{model_name}_best.pth"
    if not weights_path.exists():
        print(f"No weights found at {weights_path}. Train the model first.")
        return

    # Load trained weights into the model
    model.load_state_dict(torch.load(weights_path, map_location=DEVICE, weights_only=True))
    model = model.to(DEVICE)

    # Use the test split with no sampling (raw distribution) for fair evaluation
    _, _, test_loader = get_dataloaders(sampling="none")
    y_true, y_pred, y_prob = get_predictions(model, test_loader, DEVICE)

    # Per-class precision, recall, F1 breakdown
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4))

    # Weighted-average metrics (accounts for class imbalance)
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted",
    )
    # One-vs-rest AUC using softmax probabilities
    auc = roc_auc_score(y_true, y_prob, multi_class="ovr", average="weighted")

    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"AUC-ROC:   {auc:.4f}")

    # Generate and save visualizations
    plot_confusion_matrix(y_true, y_pred, model_name)
    plot_training_curves(model_name)
    print(f"\nFigures saved to {FIGURE_DIR}")

    return {"accuracy": acc, "precision": precision, "recall": recall,
            "f1": f1, "auc_roc": auc}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate trained models")
    parser.add_argument("--model", choices=["baseline", "improved", "both"], default="both")
    args = parser.parse_args()

    if args.model == "both":
        results = {}
        for name in ["baseline", "improved"]:
            results[name] = evaluate_model(name)
        if all(v is not None for v in results.values()):
            print(f"\n{'='*60}")
            print("Comparison Summary")
            print(f"{'='*60}")
            for metric in ["accuracy", "f1", "auc_roc"]:
                b = results["baseline"][metric]
                i = results["improved"][metric]
                diff = i - b
                print(f"{metric:>10s}: baseline={b:.4f}  improved={i:.4f}  diff={diff:+.4f}")
    else:
        evaluate_model(args.model)
