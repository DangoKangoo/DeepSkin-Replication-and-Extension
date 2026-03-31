"""Training loop for baseline and improved models."""

import argparse
import json
import time
from pathlib import Path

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
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="Train", leave=False):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    return running_loss / total, correct / total


@torch.no_grad()
def validate(model, loader, criterion, device):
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
          apply_dull_razor: bool = False):
    """Full training pipeline."""
    print(f"Training {model_name} on {DEVICE}")
    print(f"Sampling: {sampling} | Dull Razor: {apply_dull_razor}")

    # Build model
    if model_name == "baseline":
        model = build_baseline_model(pretrained=True)
    elif model_name == "improved":
        model = build_improved_model(pretrained=True)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    model = model.to(DEVICE)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {param_count:,}")

    # Data
    train_loader, val_loader, _ = get_dataloaders(
        sampling=sampling, apply_dull_razor=apply_dull_razor,
    )

    # Training setup
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS) if model_name == "improved" else None

    # Training history
    history = {
        "train_loss": [], "train_acc": [],
        "val_loss": [], "val_acc": [],
    }
    best_val_acc = 0.0

    for epoch in range(1, NUM_EPOCHS + 1):
        start = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, DEVICE,
        )
        val_loss, val_acc = validate(model, val_loader, criterion, DEVICE)

        if scheduler:
            scheduler.step()

        elapsed = time.time() - start

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch {epoch:02d}/{NUM_EPOCHS} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | "
            f"{elapsed:.1f}s"
        )

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            MODEL_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), MODEL_DIR / f"{model_name}_best.pth")
            print(f"  -> Saved best model (val_acc={val_acc:.4f})")

    # Save training history
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOG_DIR / f"{model_name}_history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nTraining complete. Best val accuracy: {best_val_acc:.4f}")
    return model, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train skin lesion classifier")
    parser.add_argument("--model", choices=["baseline", "improved"], default="baseline")
    parser.add_argument("--sampling", choices=["oversample", "undersample", "none"], default="oversample")
    parser.add_argument("--dull-razor", action="store_true", help="Apply dull razor hair removal")
    args = parser.parse_args()

    train(model_name=args.model, sampling=args.sampling, apply_dull_razor=args.dull_razor)
