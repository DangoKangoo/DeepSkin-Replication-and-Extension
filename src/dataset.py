"""HAM10000 dataset loading, splitting, and sampling."""

import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import train_test_split

from src.config import (
    DATA_DIR, NUM_CLASSES, CLASS_NAMES, BATCH_SIZE, NUM_WORKERS,
    RANDOM_SEED, SPLIT_RATIOS,
)
from src.preprocessing import dull_razor, get_train_transforms, get_val_transforms


class HAM10000Dataset(Dataset):
    """PyTorch dataset for HAM10000 skin lesion images."""

    def __init__(self, df: pd.DataFrame, image_dir: Path, transform=None,
                 apply_dull_razor: bool = False):
        self.df = df.reset_index(drop=True)
        self.image_dir = image_dir
        self.transform = transform
        self.apply_dull_razor = apply_dull_razor
        self.label_map = {name: i for i, name in enumerate(CLASS_NAMES)}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image_id = row["image_id"]
        label = self.label_map[row["dx"]]

        # Try common image extensions
        img_path = None
        for ext in [".jpg", ".png", ".jpeg"]:
            candidate = self.image_dir / f"{image_id}{ext}"
            if candidate.exists():
                img_path = candidate
                break

        if img_path is None:
            raise FileNotFoundError(f"Image not found for {image_id} in {self.image_dir}")

        image = np.array(Image.open(img_path).convert("RGB"))

        if self.apply_dull_razor:
            image = dull_razor(image)

        image = Image.fromarray(image)

        if self.transform:
            image = self.transform(image)

        return image, label


def load_metadata() -> pd.DataFrame:
    """Load HAM10000 metadata CSV."""
    csv_path = DATA_DIR / "HAM10000_metadata.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Metadata not found at {csv_path}. "
            "Download HAM10000 and place files in data/."
        )
    return pd.read_csv(csv_path)


def split_data(df: pd.DataFrame):
    """Stratified train/val/test split."""
    train_ratio, val_ratio, _ = SPLIT_RATIOS

    train_df, temp_df = train_test_split(
        df, test_size=(1 - train_ratio),
        stratify=df["dx"], random_state=RANDOM_SEED,
    )
    relative_val = val_ratio / (1 - train_ratio)
    val_df, test_df = train_test_split(
        temp_df, test_size=(1 - relative_val),
        stratify=temp_df["dx"], random_state=RANDOM_SEED,
    )
    return train_df, val_df, test_df


def get_oversampling_sampler(df: pd.DataFrame):
    """Create a WeightedRandomSampler to handle class imbalance (oversampling)."""
    label_map = {name: i for i, name in enumerate(CLASS_NAMES)}
    labels = df["dx"].map(label_map).values
    class_counts = np.bincount(labels, minlength=NUM_CLASSES)
    class_weights = 1.0 / class_counts
    sample_weights = class_weights[labels]
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )


def get_dataloaders(sampling: str = "oversample", apply_dull_razor: bool = False):
    """Build train/val/test DataLoaders.

    Args:
        sampling: "oversample", "undersample", or "none"
        apply_dull_razor: whether to apply hair removal preprocessing
    """
    df = load_metadata()
    image_dir = DATA_DIR  # images expected directly in data/

    train_df, val_df, test_df = split_data(df)

    if sampling == "undersample":
        # Downsample majority classes to match the smallest class
        min_count = train_df["dx"].value_counts().min()
        train_df = (
            train_df.groupby("dx")
            .apply(lambda x: x.sample(n=min_count, random_state=RANDOM_SEED))
            .reset_index(drop=True)
        )

    train_dataset = HAM10000Dataset(
        train_df, image_dir, transform=get_train_transforms(),
        apply_dull_razor=apply_dull_razor,
    )
    val_dataset = HAM10000Dataset(
        val_df, image_dir, transform=get_val_transforms(),
        apply_dull_razor=apply_dull_razor,
    )
    test_dataset = HAM10000Dataset(
        test_df, image_dir, transform=get_val_transforms(),
        apply_dull_razor=apply_dull_razor,
    )

    sampler = None
    shuffle = True
    if sampling == "oversample":
        sampler = get_oversampling_sampler(train_df)
        shuffle = False  # sampler and shuffle are mutually exclusive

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
