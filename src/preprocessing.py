import cv2
import numpy as np
from torchvision import transforms

from src.config import IMAGE_SIZE


def dull_razor(image: np.ndarray) -> np.ndarray:
    """Remove hair artifacts using blackhat morphology + inpainting."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    # detect hair at horizontal, vertical, and diagonal orientations
    kernel_size = 25
    kernels = [
        cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, 1)),
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, kernel_size)),
        cv2.getStructuringElement(cv2.MORPH_CROSS, (kernel_size, kernel_size)),
    ]

    closed_images = [cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k) for k in kernels]
    combined = np.maximum(closed_images[0], np.maximum(closed_images[1], closed_images[2]))

    _, mask = cv2.threshold(combined, 10, 255, cv2.THRESH_BINARY)
    result = cv2.inpaint(image, mask, inpaintRadius=6, flags=cv2.INPAINT_TELEA)
    return result


def get_train_transforms():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def get_val_transforms():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
