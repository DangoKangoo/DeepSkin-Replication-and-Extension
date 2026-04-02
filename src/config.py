from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
IMAGE_DIR = DATA_DIR / "images"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODEL_DIR = OUTPUT_DIR / "models"
FIGURE_DIR = OUTPUT_DIR / "figures"
LOG_DIR = OUTPUT_DIR / "logs"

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
IMAGE_SIZE = 224
SPLIT_RATIOS = (0.8, 0.1, 0.1)  # train / val / test
RANDOM_SEED = 42

# ── Training ───────────────────────────────────────────────────────────────
BATCH_SIZE = 32
NUM_EPOCHS = 30
LEARNING_RATE = 1e-4
DROPOUT = 0.5
NUM_WORKERS = 4

# ── Device ─────────────────────────────────────────────────────────────────
import torch
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
