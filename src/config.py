"""Central configuration for the DeepSkin replication project.

All hyperparameters, paths, and constants live here so every module
pulls from a single source of truth.
"""

from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
# All paths are derived from PROJECT_ROOT so the project is portable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
IMAGE_DIR = DATA_DIR / "images"          # raw HAM10000 JPEG images
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODEL_DIR = OUTPUT_DIR / "models"        # saved .pth weight files
FIGURE_DIR = OUTPUT_DIR / "figures"      # plots, confusion matrices, etc.
LOG_DIR = OUTPUT_DIR / "logs"            # training histories and benchmark results

# ── Dataset ────────────────────────────────────────────────────────────────
NUM_CLASSES = 7
# Order matches one-hot columns in labels.csv: MEL,NV,BCC,AKIEC,BKL,DF,VASC
CLASS_NAMES = [
    "MEL",    # Melanoma
    "NV",     # Melanocytic nevi
    "BCC",    # Basal cell carcinoma
    "AKIEC",  # Actinic keratoses
    "BKL",    # Benign keratosis
    "DF",     # Dermatofibroma
    "VASC",   # Vascular lesions
]
IMAGE_SIZE = 224                          # input resolution expected by both models
SPLIT_RATIOS = (0.8, 0.1, 0.1)           # train / val / test
RANDOM_SEED = 42                          # fixed seed for reproducibility

# ── Training ───────────────────────────────────────────────────────────────
BATCH_SIZE = 32
NUM_EPOCHS = 30
LEARNING_RATE = 1e-4                      # default Adam learning rate
DROPOUT = 0.5                             # dropout before final classification layer
NUM_WORKERS = 4                           # parallel data loading workers

# ── Device ─────────────────────────────────────────────────────────────────
import torch
# Automatically use GPU if available, otherwise fall back to CPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
