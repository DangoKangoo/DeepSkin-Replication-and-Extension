"""HAM10000 dataset loading, splitting, and sampling."""

import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import train_test_split

from src.config import (
    DATA_DIR, IMAGE_DIR, NUM_CLASSES, CLASS_NAMES, BATCH_SIZE, NUM_WORKERS,
    RANDOM_SEED, SPLIT_RATIOS,
)
from src.preprocessing import dull_razor, get_train_transforms, get_val_transforms


class HAM10000Dataset(Dataset):
    """PyTorch dataset for HAM10000 skin lesion images.

    Each sample returns (image_tensor, label_int) where label_int is
    the index into CLASS_NAMES (0-6).
    """

    def __init__(self, df: pd.DataFrame, image_dir: Path, transform=None,
                 apply_dull_razor: bool = False):
        self.df = df.reset_index(drop=True)  # ensure contiguous 0-based indexing
        self.image_dir = image_dir
        self.transform = transform
        self.apply_dull_razor = apply_dull_razor

    def __len__(self):
        """Return the total number of images in this split."""
        return len(self.df)

    def __getitem__(self, idx):
        """Load a single image and its label by index.

        Pipeline: read JPEG -> optional hair removal -> augmentation transforms -> tensor.
        """
        row = self.df.iloc[idx]
        image_id = row["image"]
        label = row["label"]

        img_path = self.image_dir / f"{image_id}.jpg"
        if not img_path.exists():
            raise FileNotFoundError(f"Image not found: {img_path}")

        # Load as RGB numpy array for optional DullRazor preprocessing
        image = np.array(Image.open(img_path).convert("RGB"))

        # Apply hair artifact removal if enabled
        if self.apply_dull_razor:
            image = dull_razor(image)

        # Convert back to PIL for torchvision transforms
        image = Image.fromarray(image)

        if self.transform:
            image = self.transform(image)

        return image, label


def load_metadata() -> pd.DataFrame:
    """Load labels.csv and convert one-hot encoding to integer labels.

    CSV format: image,MEL,NV,BCC,AKIEC,BKL,DF,VASC (one-hot)
    Returns DataFrame with columns: image, label (int), class_name (str)
    """
    csv_path = DATA_DIR / "labels.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Labels not found at {csv_path}. "
            "Place labels.csv in data/."
        )

    df = pd.read_csv(csv_path)

    # Convert one-hot columns to integer label (index of the 1.0 column)
    onehot_cols = CLASS_NAMES  # MEL, NV, BCC, AKIEC, BKL, DF, VASC
    df["label"] = df[onehot_cols].values.argmax(axis=1)
    df["class_name"] = df["label"].map(lambda i: CLASS_NAMES[i])

    return df[["image", "label", "class_name"]]


def split_data(df: pd.DataFrame):
    """Stratified train/val/test split (80/10/10 by default).

    Uses two-step splitting: first separate train from the rest, then
    split the remainder into val and test. Stratification ensures each
    split has roughly the same class distribution.
    """
    train_ratio, val_ratio, _ = SPLIT_RATIOS

    # Step 1: split off training data
    train_df, temp_df = train_test_split(
        df, test_size=(1 - train_ratio),
        stratify=df["label"], random_state=RANDOM_SEED,
    )
    # Step 2: split the remaining 20% into val (10%) and test (10%)
    # relative_val converts the global ratio to a proportion of the remainder
    relative_val = val_ratio / (1 - train_ratio)
    val_df, test_df = train_test_split(
        temp_df, test_size=(1 - relative_val),
        stratify=temp_df["label"], random_state=RANDOM_SEED,
    )
    return train_df, val_df, test_df


def get_oversampling_sampler(df: pd.DataFrame):
    """Create a WeightedRandomSampler to handle class imbalance (oversampling).

    Rare classes get higher sampling weights so every class is seen
    roughly equally during training, which helps with the heavy NV-class
    imbalance in HAM10000.
    """
    labels = df["label"].values
    class_counts = np.bincount(labels, minlength=NUM_CLASSES)
    # Inverse frequency: rare classes get higher weight
    class_weights = 1.0 / class_counts
    # Assign each sample the weight of its class
    sample_weights = class_weights[labels]
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,  # required for oversampling (draws more than exist)
    )


def get_dataloaders(sampling: str = "oversample", apply_dull_razor: bool = False):
    """Build train/val/test DataLoaders.

    Args:
        sampling: "oversample", "undersample", or "none"
        apply_dull_razor: whether to apply hair removal preprocessing
    """
    df = load_metadata()

    train_df, val_df, test_df = split_data(df)

    # Undersampling: trim every class to the size of the smallest class
    if sampling == "undersample":
        min_count = train_df["label"].value_counts().min()
        train_df = (
            train_df.groupby("label")
            .apply(lambda x: x.sample(n=min_count, random_state=RANDOM_SEED))
            .reset_index(drop=True)
        )

    # Build Dataset objects — training uses augmentations, val/test do not
    train_dataset = HAM10000Dataset(
        train_df, IMAGE_DIR, transform=get_train_transforms(),
        apply_dull_razor=apply_dull_razor,
    )
    val_dataset = HAM10000Dataset(
        val_df, IMAGE_DIR, transform=get_val_transforms(),
        apply_dull_razor=apply_dull_razor,
    )
    test_dataset = HAM10000Dataset(
        test_df, IMAGE_DIR, transform=get_val_transforms(),
        apply_dull_razor=apply_dull_razor,
    )

    # When oversampling, the sampler replaces shuffle (PyTorch doesn't allow both)
    sampler = None
    shuffle = True
    if sampling == "oversample":
        sampler = get_oversampling_sampler(train_df)
        shuffle = False

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=shuffle,
        sampler=sampler, num_workers=NUM_WORKERS, pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True,
    )

    return train_loader, val_loader, test_loader
