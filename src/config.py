from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
IMAGE_DIR = DATA_DIR / "images"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODEL_DIR = OUTPUT_DIR / "models"
FIGURE_DIR = OUTPUT_DIR / "figures"
LOG_DIR = OUTPUT_DIR / "logs"

NUM_CLASSES = 7
# order matches one-hot columns in labels.csv
CLASS_NAMES = [
    "MEL",
    "NV",
    "BCC",
    "AKIEC",
    "BKL",
    "DF",
    "VASC",
]
IMAGE_SIZE = 224
SPLIT_RATIOS = (0.8, 0.1, 0.1)
RANDOM_SEED = 42

BATCH_SIZE = 32
NUM_EPOCHS = 30
LEARNING_RATE = 1e-4
DROPOUT = 0.5
NUM_WORKERS = 4

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
