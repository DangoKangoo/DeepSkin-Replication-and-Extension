"""Hyperparameter tuning: grid search over learning rate and dropout for the improved model."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import json
import itertools

from src.config import LOG_DIR
from src.train import train


# Tuning grid
LR_OPTIONS = [5e-5, 1e-4, 3e-4]
DROPOUT_OPTIONS = [0.3, 0.5]
TUNING_EPOCHS = 15  # shorter runs to find best config


def run_grid_search(model_name: str = "improved"):
    """Run grid search over lr and dropout, return best config."""
    grid = list(itertools.product(LR_OPTIONS, DROPOUT_OPTIONS))
    results = []

    print(f"Tuning {model_name} — {len(grid)} configs x {TUNING_EPOCHS} epochs each")
    print(f"Grid: LR={LR_OPTIONS}, Dropout={DROPOUT_OPTIONS}\n")

    for i, (lr, dropout) in enumerate(grid, 1):
        print(f"\n{'='*60}")
        print(f"Config {i}/{len(grid)}: lr={lr}, dropout={dropout}")
        print(f"{'='*60}")

        suffix = f"tune_{model_name}_lr{lr}_drop{dropout}"

        _, history = train(
            model_name=model_name,
            sampling="oversample",
            lr=lr,
            dropout=dropout,
            epochs=TUNING_EPOCHS,
            save_suffix=suffix,
        )

        best_val_acc = max(history["val_acc"])
        best_epoch = history["val_acc"].index(best_val_acc) + 1
        final_val_loss = history["val_loss"][-1]

        result = {
            "lr": lr,
            "dropout": dropout,
            "best_val_acc": round(best_val_acc, 4),
            "best_epoch": best_epoch,
            "final_val_loss": round(final_val_loss, 4),
            "final_train_acc": round(history["train_acc"][-1], 4),
        }
        results.append(result)
        print(f"  -> Best val acc: {best_val_acc:.4f} at epoch {best_epoch}")

    # Sort by best validation accuracy
    results.sort(key=lambda r: r["best_val_acc"], reverse=True)

    # Print summary table
    print(f"\n{'='*60}")
    print(f"{'Tuning Results Summary':^60}")
    print(f"{'='*60}")
    print(f"{'LR':>10} {'Dropout':>10} {'Best Val Acc':>15} {'Best Epoch':>12}")
    print(f"{'-'*60}")
    for r in results:
        marker = " <-- best" if r == results[0] else ""
        print(f"{r['lr']:>10.0e} {r['dropout']:>10.1f} {r['best_val_acc']:>15.4f} {r['best_epoch']:>12}{marker}")

    best = results[0]
    print(f"\nBest config: lr={best['lr']}, dropout={best['dropout']}")
    print(f"Best val accuracy: {best['best_val_acc']:.4f}")

    # Save results
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    output = {"grid": results, "best": best}
    with open(LOG_DIR / "tuning_results.json", "w") as f:
        json.dump(output, f, indent=2)
    print(f"Results saved to {LOG_DIR / 'tuning_results.json'}")

    return best


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hyperparameter tuning")
    parser.add_argument("--model", choices=["baseline", "improved"], default="improved")
    parser.add_argument("--full-retrain", action="store_true",
                        help="After grid search, retrain with best config for full epochs")
    args = parser.parse_args()

    best = run_grid_search(model_name=args.model)

    if args.full_retrain:
        print(f"\n{'='*60}")
        print(f"Full retrain with best config: lr={best['lr']}, dropout={best['dropout']}")
        print(f"{'='*60}")
        train(
            model_name=args.model,
            sampling="oversample",
            lr=best["lr"],
            dropout=best["dropout"],
        )
