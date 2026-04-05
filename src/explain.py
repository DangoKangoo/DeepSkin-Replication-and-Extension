"""Explainability: GradCAM heatmaps and SHAP analysis.

Provides two complementary explanation methods:
- GradCAM: gradient-weighted class activation maps showing which image
  regions most influenced the prediction (fast, architecture-aware).
- SHAP: Shapley-value-based feature attribution using a partition masker
  (model-agnostic, theoretically grounded).
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from src.config import DEVICE, CLASS_NAMES, FIGURE_DIR, MODEL_DIR
from src.dataset import get_dataloaders
from src.models.baseline import build_baseline_model
from src.models.improved import build_improved_model
from src.preprocessing import get_val_transforms


def get_gradcam_layer(model, model_name: str):
    """Return the target convolutional layer for GradCAM.

    GradCAM needs the last conv layer before the classifier — this is
    where the highest-level spatial features live.
    """
    if model_name == "baseline":
        # DenseNet169: final conv in the last dense block
        return model.features.denseblock4.denselayer32.conv2
    else:
        # EfficientNet-B0: last convolutional block in features
        return model.features[-1][0]


def generate_gradcam(model, model_name: str, dataloader, num_samples: int = 8):
    """Generate GradCAM heatmaps for sample test images.

    Produces a 2-row figure: top row shows original images with true labels,
    bottom row shows the GradCAM overlay with predicted labels.
    """
    model.eval()
    target_layer = get_gradcam_layer(model, model_name)
    cam = GradCAM(model=model, target_layers=[target_layer])

    # Grab the first batch from the test loader
    images, labels = next(iter(dataloader))
    images = images[:num_samples]
    labels = labels[:num_samples]

    # Get model predictions for these samples
    with torch.no_grad():
        outputs = model(images.to(DEVICE))
        preds = outputs.argmax(dim=1).cpu()

    # ImageNet normalization values — needed to reverse the preprocessing for display
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    fig, axes = plt.subplots(2, num_samples, figsize=(3 * num_samples, 6))

    for i in range(num_samples):
        # GradCAM expects a single-image batch and a target class
        input_tensor = images[i].unsqueeze(0)
        target = [ClassifierOutputTarget(preds[i].item())]
        grayscale_cam = cam(input_tensor=input_tensor, targets=target)[0]

        # Reverse normalization so the image looks correct when displayed
        img = images[i].permute(1, 2, 0).numpy()
        img = (img * std + mean).clip(0, 1)

        # Top row: original image
        axes[0, i].imshow(img)
        axes[0, i].set_title(f"True: {CLASS_NAMES[labels[i]]}", fontsize=8)
        axes[0, i].axis("off")

        # Bottom row: GradCAM heatmap overlaid on the original
        cam_image = show_cam_on_image(img.astype(np.float32), grayscale_cam, use_rgb=True)
        axes[1, i].imshow(cam_image)
        axes[1, i].set_title(f"Pred: {CLASS_NAMES[preds[i]]}", fontsize=8)
        axes[1, i].axis("off")

    fig.suptitle(f"GradCAM — {model_name}", fontsize=14)
    plt.tight_layout()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / f"{model_name}_gradcam.png", dpi=150)
    plt.close(fig)
    print(f"GradCAM saved to {FIGURE_DIR / f'{model_name}_gradcam.png'}")


def generate_shap(model, model_name: str, dataloader, num_samples: int = 4):
    """Generate SHAP explanations using a partition-based image explainer.

    Uses shap.Explainer with an inpainting masker instead of GradientExplainer,
    which has compatibility issues with PyTorch 2.6+ autograd hooks.

    The output figure shows original images next to SHAP attribution heatmaps
    highlighting which pixels contributed most to the predicted class.
    """
    import shap

    model.eval()
    # SHAP runs on CPU to avoid GPU memory issues with repeated forward passes
    model_cpu = model.cpu()

    # Grab sample images from the test set
    test_images, test_labels = next(iter(dataloader))
    test_images = test_images[:num_samples]
    test_labels = test_labels[:num_samples]

    # Reverse ImageNet normalization for display and SHAP input
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    test_np = test_images.numpy().transpose(0, 2, 3, 1)  # (N, H, W, 3)
    test_np = (test_np * std + mean).clip(0, 1)

    # SHAP's image masker expects 0-255 float input
    test_255 = (test_np * 255).astype(np.float32)

    def predict_fn(images):
        """Wrapper that converts SHAP's (N, H, W, 3) 0-255 input into
        normalized tensors and returns softmax probabilities."""
        import torch as _torch
        imgs = _torch.tensor(images, dtype=_torch.float32).permute(0, 3, 1, 2) / 255.0
        _mean = _torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        _std = _torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        imgs = (imgs - _mean) / _std
        with _torch.no_grad():
            out = model_cpu(imgs)
            probs = _torch.softmax(out, dim=1)
        return probs.numpy()

    # Inpaint masker: when a region is "masked off", it gets inpainted
    # rather than zeroed out, giving more realistic counterfactuals
    masker = shap.maskers.Image("inpaint_telea", test_255[0].shape)
    explainer = shap.Explainer(predict_fn, masker, output_names=CLASS_NAMES)

    # max_evals controls fidelity vs speed — 300 is a practical balance
    shap_values = explainer(test_255, max_evals=300)

    # Get predicted classes for labeling the plots
    with torch.no_grad():
        preds = model_cpu(test_images).argmax(dim=1)

    fig, axes = plt.subplots(num_samples, 2, figsize=(8, 4 * num_samples))
    if num_samples == 1:
        axes = axes[np.newaxis, :]

    for i in range(num_samples):
        pred_class = preds[i].item()

        # Left column: original image with ground-truth label
        axes[i, 0].imshow(test_np[i])
        axes[i, 0].set_title(f"True: {CLASS_NAMES[test_labels[i]]}", fontsize=10)
        axes[i, 0].axis("off")

        # Right column: SHAP attribution heatmap overlaid on the image
        # SHAP values shape: (H, W, 3, num_classes) — extract predicted class, average over RGB
        shap_for_pred = shap_values.values[i][:, :, :, pred_class]  # (H, W, 3)
        shap_magnitude = np.abs(shap_for_pred).mean(axis=-1)  # (H, W)

        axes[i, 1].imshow(test_np[i])
        axes[i, 1].imshow(shap_magnitude, cmap="hot", alpha=0.5)
        axes[i, 1].set_title(f"SHAP — Pred: {CLASS_NAMES[pred_class]}", fontsize=10)
        axes[i, 1].axis("off")

    fig.suptitle(f"SHAP Explanations — {model_name}", fontsize=14)
    plt.tight_layout()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / f"{model_name}_shap.png", dpi=150)
    plt.close(fig)
    print(f"SHAP saved to {FIGURE_DIR / f'{model_name}_shap.png'}")

    # Move model back to original device after SHAP is done
    model.to(DEVICE)


def explain(model_name: str):
    """Run the full explainability pipeline (GradCAM + SHAP) for a trained model.

    Loads the best checkpoint, then generates both GradCAM heatmaps and
    SHAP attribution maps using images from the test split.
    """
    print(f"Generating explanations for {model_name}...")

    # Build architecture without pretrained weights — we load our own checkpoint
    if model_name == "baseline":
        model = build_baseline_model(pretrained=False)
    else:
        model = build_improved_model(pretrained=False)

    weights_path = MODEL_DIR / f"{model_name}_best.pth"
    if not weights_path.exists():
        print(f"No weights at {weights_path}. Train first.")
        return

    model.load_state_dict(torch.load(weights_path, map_location=DEVICE, weights_only=True))
    model = model.to(DEVICE)

    # Use test split with no sampling for representative explanations
    _, _, test_loader = get_dataloaders(sampling="none")

    generate_gradcam(model, model_name, test_loader)
    generate_shap(model, model_name, test_loader)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Model explainability")
    parser.add_argument("--model", choices=["baseline", "improved", "both"], default="both")
    args = parser.parse_args()

    if args.model == "both":
        for name in ["baseline", "improved"]:
            explain(name)
    else:
        explain(args.model)
