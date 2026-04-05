"""Preprocessing utilities: DullRazor hair removal and image transforms.

Provides the image augmentation pipeline for training and the
deterministic transform pipeline for validation/test evaluation.
"""

import cv2
import numpy as np
from torchvision import transforms

from src.config import IMAGE_SIZE


def dull_razor(image: np.ndarray) -> np.ndarray:
    """Remove hair artifacts from dermoscopic images using the DullRazor method.

    Hair strands can obscure lesion features and hurt classification.
    Steps:
        1. Detect dark hair-like structures using blackhat morphology
           with three differently oriented kernels (horizontal, vertical, cross).
        2. Combine the detections and threshold into a binary mask.
        3. Inpaint the masked regions so the model sees clean skin instead of hair.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    # Three structuring elements capture hair at different angles
    kernel_size = 25
    kernels = [
        cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, 1)),  # horizontal
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, kernel_size)),  # vertical
        cv2.getStructuringElement(cv2.MORPH_CROSS, (kernel_size, kernel_size)),  # diagonal
    ]

    # Blackhat transform highlights dark thin structures (hair) on lighter background
    closed_images = [cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k) for k in kernels]
    # Take the per-pixel maximum across all orientations
    combined = np.maximum(closed_images[0], np.maximum(closed_images[1], closed_images[2]))

    # Threshold to create binary hair mask (pixels > 10 are considered hair)
    _, mask = cv2.threshold(combined, 10, 255, cv2.THRESH_BINARY)

    # Fill in hair regions using Telea inpainting algorithm
    result = cv2.inpaint(image, mask, inpaintRadius=6, flags=cv2.INPAINT_TELEA)
    return result


def get_train_transforms():
    """Augmentation transforms for training (matches paper: resize, flip, rotate, normalize).

    Augmentations help the model generalize by artificially increasing
    training set diversity — especially important given HAM10000's class imbalance.
    ImageNet normalization values are used because both models are pretrained on ImageNet.
    """
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        # ImageNet mean and std — required for pretrained backbone compatibility
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def get_val_transforms():
    """Deterministic transforms for validation/test (no augmentation).

    Only resizing and normalization — no randomness, so evaluation
    results are reproducible across runs.
    """
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
