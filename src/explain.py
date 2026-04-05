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
    """Return the last conv layer — where spatial features are richest."""
    if model_name == "baseline":
        return model.features.denseblock4.denselayer32.conv2
    else:
        return model.features[-1][0]


def generate_gradcam(model, model_name: str, dataloader, num_samples: int = 8):
    model.eval()
    target_layer = get_gradcam_layer(model, model_name)
    cam = GradCAM(model=model, target_layers=[target_layer])

    images, labels = next(iter(dataloader))
    images = images[:num_samples]
    labels = labels[:num_samples]

    with torch.no_grad():
        outputs = model(images.to(DEVICE))
        preds = outputs.argmax(dim=1).cpu()

    # reverse ImageNet normalization for display
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    fig, axes = plt.subplots(2, num_samples, figsize=(3 * num_samples, 6))

    for i in range(num_samples):
        input_tensor = images[i].unsqueeze(0)
        target = [ClassifierOutputTarget(preds[i].item())]
        grayscale_cam = cam(input_tensor=input_tensor, targets=target)[0]

        img = images[i].permute(1, 2, 0).numpy()
        img = (img * std + mean).clip(0, 1)

        axes[0, i].imshow(img)
        axes[0, i].set_title(f"True: {CLASS_NAMES[labels[i]]}", fontsize=8)
        axes[0, i].axis("off")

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
    """SHAP using partition masker — GradientExplainer has issues with PyTorch 2.6."""
    import shap

    model.eval()
    # run SHAP on CPU to avoid memory issues with repeated forward passes
    model_cpu = model.cpu()

    test_images, test_labels = next(iter(dataloader))
    test_images = test_images[:num_samples]
    test_labels = test_labels[:num_samples]

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    test_np = test_images.numpy().transpose(0, 2, 3, 1)
    test_np = (test_np * std + mean).clip(0, 1)
    test_255 = (test_np * 255).astype(np.float32)

    def predict_fn(images):
        import torch as _torch
        imgs = _torch.tensor(images, dtype=_torch.float32).permute(0, 3, 1, 2) / 255.0
        _mean = _torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        _std = _torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        imgs = (imgs - _mean) / _std
        with _torch.no_grad():
            out = model_cpu(imgs)
            probs = _torch.softmax(out, dim=1)
        return probs.numpy()

    masker = shap.maskers.Image("inpaint_telea", test_255[0].shape)
    explainer = shap.Explainer(predict_fn, masker, output_names=CLASS_NAMES)
    shap_values = explainer(test_255, max_evals=300)

    with torch.no_grad():
        preds = model_cpu(test_images).argmax(dim=1)

    fig, axes = plt.subplots(num_samples, 2, figsize=(8, 4 * num_samples))
    if num_samples == 1:
        axes = axes[np.newaxis, :]

    for i in range(num_samples):
        pred_class = preds[i].item()

        axes[i, 0].imshow(test_np[i])
        axes[i, 0].set_title(f"True: {CLASS_NAMES[test_labels[i]]}", fontsize=10)
        axes[i, 0].axis("off")

        # shap_values shape: (H, W, 3, num_classes) — pick predicted class, avg over channels
        shap_for_pred = shap_values.values[i][:, :, :, pred_class]
        shap_magnitude = np.abs(shap_for_pred).mean(axis=-1)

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

    model.to(DEVICE)


def explain(model_name: str):
    print(f"Generating explanations for {model_name}...")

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

    _, _, test_loader = get_dataloaders(sampling="none")

    generate_gradcam(model, model_name, test_loader)
    generate_shap(model, model_name, test_loader)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["baseline", "improved", "both"], default="both")
    args = parser.parse_args()

    if args.model == "both":
        for name in ["baseline", "improved"]:
            explain(name)
    else:
        explain(args.model)
