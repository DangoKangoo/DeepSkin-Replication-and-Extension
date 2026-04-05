"""Training loop for baseline and improved models.

Supports both the DenseNet169 baseline replication and the EfficientNet-B0
improved model. Can be run directly from the command line or imported by
the tuning script.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import json
import time

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from src.config import (
    DEVICE, NUM_EPOCHS, LEARNING_RATE, MODEL_DIR, LOG_DIR,
)
from src.dataset import get_dataloaders
from src.models.baseline import build_baseline_model
from src.models.improved import build_improved_model


def train_one_epoch(model, loader, criterion, optimizer, device):
    """Run one full pass over the training set, updating model weights.

    Returns:
        Tuple of (average_loss, accuracy) for the epoch.
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="Train", leave=False):
        images, labels = images.to(device), labels.to(device)

        # Standard forward-backward-update cycle
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        # Accumulate batch statistics (weighted by batch size for correct averaging)
        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    return running_loss / total, correct / total


@torch.no_grad()
def validate(model, loader, criterion, device):
    """Evaluate model on validation set without computing gradients.

    Returns:
        Tuple of (average_loss, accuracy) for the validation set.
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="Val", leave=False):
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    return running_loss / total, correct / total


def train(model_name: str = "baseline", sampling: str = "oversample",
          apply_dull_razor: bool = False, lr: float = None, dropout: float = None,
          epochs: int = None, save_suffix: str = None):
    """Full training pipeline.

    Args:
        model_name: "baseline" or "improved"
        sampling: "oversample", "undersample", or "none"
        apply_dull_razor: whether to apply hair removal preprocessing
        lr: learning rate override (defaults to config LEARNING_RATE)
        dropout: dropout rate override (defaults to config DROPOUT)
        epochs: epoch count override (defaults to config NUM_EPOCHS)
        save_suffix: custom suffix for saved model/history files (defaults to model_name)
    """
    lr = lr or LEARNING_RATE
    num_epochs = epochs or NUM_EPOCHS
    save_name = save_suffix or model_name

    print(f"Training {model_name} on {DEVICE}")
    print(f"Sampling: {sampling} | Dull Razor: {apply_dull_razor}")
    print(f"LR: {lr} | Dropout: {dropout or 'default'} | Epochs: {num_epochs}")

    # ── Model setup ──────────────────────────────────────────────────────
    if model_name == "baseline":
        model = build_baseline_model(pretrained=True, dropout=dropout)
    elif model_name == "improved":
        model = build_improved_model(pretrained=True, dropout=dropout)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    model = model.to(DEVICE)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {param_count:,}")

    # ── Data loaders ──────────────────────────────────────────────────────
    # We only need train and val loaders here; test loader is used in evaluate.py
    train_loader, val_loader, _ = get_dataloaders(
        sampling=sampling, apply_dull_razor=apply_dull_razor,
    )

    # ── Optimizer and scheduler ───────────────────────────────────────────
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=lr)
    # Cosine annealing gradually reduces the LR — only used for the improved model
    # to squeeze out extra performance during fine-tuning
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs) if model_name == "improved" else None

    # ── Training loop ─────────────────────────────────────────────────────
    history = {
        "train_loss": [], "train_acc": [],
        "val_loss": [], "val_acc": [],
    }
    best_val_acc = 0.0

    for epoch in range(1, num_epochs + 1):
        start = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, DEVICE,
        )
        val_loss, val_acc = validate(model, val_loader, criterion, DEVICE)

        # Step the scheduler after each epoch (if active)
        if scheduler:
            scheduler.step()

        elapsed = time.time() - start

        # Record metrics for later plotting
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch {epoch:02d}/{num_epochs} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | "
            f"{elapsed:.1f}s"
        )

        # Checkpoint: only keep the model with the highest validation accuracy
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            MODEL_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), MODEL_DIR / f"{save_name}_best.pth")
            print(f"  -> Saved best model (val_acc={val_acc:.4f})")

    # Save full training history as JSON for plotting in evaluate.py
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOG_DIR / f"{save_name}_history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nTraining complete. Best val accuracy: {best_val_acc:.4f}")
    return model, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train skin lesion classifier")
    parser.add_argument("--model", choices=["baseline", "improved"], default="baseline")
    parser.add_argument("--sampling", choices=["oversample", "undersample", "none"], default="oversample")
    parser.add_argument("--dull-razor", action="store_true", help="Apply dull razor hair removal")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate override")
    parser.add_argument("--dropout", type=float, default=None, help="Dropout rate override")
    parser.add_argument("--epochs", type=int, default=None, help="Number of epochs override")
    args = parser.parse_args()

    train(model_name=args.model, sampling=args.sampling,
          apply_dull_razor=args.dull_razor, lr=args.lr,
          dropout=args.dropout, epochs=args.epochs)
