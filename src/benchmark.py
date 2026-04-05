"""Runtime benchmarking: compare baseline vs improved model efficiency.

Measures parameter count, inference latency, GPU memory usage, and
checkpoint size — used in the technical report to justify the
EfficientNet-B0 improvement over DenseNet169.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import json
import time

import torch

from src.config import DEVICE, MODEL_DIR, LOG_DIR, NUM_CLASSES
from src.models.baseline import build_baseline_model
from src.models.improved import build_improved_model


def count_parameters(model):
    """Count total and trainable parameters in the model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def measure_inference_speed(model, device, input_size=(1, 3, 224, 224),
                            warmup_runs=20, timed_runs=100):
    """Measure average inference time per image in milliseconds.

    Runs several warmup passes first to let the GPU reach steady state,
    then times a larger batch of runs and averages.
    """
    model.eval()
    dummy = torch.randn(*input_size, device=device)

    # Warmup: let GPU kernels compile and caches fill
    with torch.no_grad():
        for _ in range(warmup_runs):
            model(dummy)

    # Sync GPU before starting the timer (ensures warmup is truly done)
    if device.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(timed_runs):
            model(dummy)
    # Sync again so all GPU work is finished before we stop the timer
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    return (elapsed / timed_runs) * 1000  # convert to ms per image


def measure_gpu_memory(model, device, input_size=(1, 3, 224, 224)):
    """Measure peak GPU memory allocated during a single inference pass (MB).

    Returns None when running on CPU since the metric isn't meaningful.
    """
    if device.type != "cuda":
        return None

    model.eval()
    # Reset stats so we only capture this model's memory footprint
    torch.cuda.reset_peak_memory_stats(device)
    dummy = torch.randn(*input_size, device=device)

    with torch.no_grad():
        model(dummy)

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    return peak_mb


def get_checkpoint_size_mb(model_name: str):
    """Get the on-disk size of the saved model checkpoint in MB."""
    path = MODEL_DIR / f"{model_name}_best.pth"
    if path.exists():
        return path.stat().st_size / (1024 ** 2)
    return None


def get_avg_epoch_time(model_name: str):
    """Return the number of epochs the model was trained for.

    Note: per-epoch timing isn't stored in the current history format,
    so this returns the epoch count as a proxy.
    """
    history_path = LOG_DIR / f"{model_name}_history.json"
    if not history_path.exists():
        return None
    with open(history_path) as f:
        history = json.load(f)
    return len(history.get("train_loss", []))


def benchmark(model_name: str):
    """Run all benchmarks for a single model."""
    if model_name == "baseline":
        model = build_baseline_model(pretrained=False)
    else:
        model = build_improved_model(pretrained=False)

    # Load weights if available
    weights_path = MODEL_DIR / f"{model_name}_best.pth"
    if weights_path.exists():
        model.load_state_dict(
            torch.load(weights_path, map_location=DEVICE, weights_only=True)
        )

    model = model.to(DEVICE)

    total_params, trainable_params = count_parameters(model)
    inference_ms = measure_inference_speed(model, DEVICE)
    gpu_memory_mb = measure_gpu_memory(model, DEVICE)
    checkpoint_mb = get_checkpoint_size_mb(model_name)
    num_epochs = get_avg_epoch_time(model_name)

    return {
        "model": model_name,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "inference_ms": round(inference_ms, 2),
        "gpu_memory_mb": round(gpu_memory_mb, 1) if gpu_memory_mb else None,
        "checkpoint_mb": round(checkpoint_mb, 1) if checkpoint_mb else None,
        "epochs_trained": num_epochs,
    }


def print_comparison(results: dict):
    """Print a formatted comparison table."""
    b = results.get("baseline", {})
    i = results.get("improved", {})

    def fmt_params(n):
        if n is None:
            return "N/A"
        if n >= 1e6:
            return f"{n / 1e6:.1f}M"
        return f"{n / 1e3:.1f}K"

    print(f"\n{'='*60}")
    print(f"{'Runtime Benchmark Comparison':^60}")
    print(f"{'='*60}")
    print(f"{'Metric':<25} {'Baseline':>15} {'Improved':>15}")
    print(f"{'-'*60}")
    print(f"{'Total Params':<25} {fmt_params(b.get('total_params')):>15} {fmt_params(i.get('total_params')):>15}")
    print(f"{'Trainable Params':<25} {fmt_params(b.get('trainable_params')):>15} {fmt_params(i.get('trainable_params')):>15}")
    print(f"{'Checkpoint Size (MB)':<25} {b.get('checkpoint_mb', 'N/A'):>15} {i.get('checkpoint_mb', 'N/A'):>15}")
    print(f"{'Inference (ms/image)':<25} {b.get('inference_ms', 'N/A'):>15} {i.get('inference_ms', 'N/A'):>15}")
    print(f"{'Peak GPU Memory (MB)':<25} {b.get('gpu_memory_mb', 'N/A'):>15} {i.get('gpu_memory_mb', 'N/A'):>15}")
    print(f"{'Epochs Trained':<25} {b.get('epochs_trained', 'N/A'):>15} {i.get('epochs_trained', 'N/A'):>15}")
    print(f"{'='*60}")

    # Efficiency ratio
    if b.get('trainable_params') and i.get('trainable_params'):
        ratio = b['trainable_params'] / i['trainable_params']
        print(f"\nParameter reduction: {ratio:.1f}x fewer params in improved model")
    if b.get('inference_ms') and i.get('inference_ms'):
        speedup = b['inference_ms'] / i['inference_ms']
        print(f"Inference speedup:   {speedup:.2f}x {'faster' if speedup > 1 else 'slower'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark model runtime performance")
    parser.add_argument("--model", choices=["baseline", "improved", "both"], default="both")
    args = parser.parse_args()

    results = {}
    if args.model == "both":
        for name in ["baseline", "improved"]:
            print(f"Benchmarking {name}...")
            results[name] = benchmark(name)
        print_comparison(results)
    else:
        results[args.model] = benchmark(args.model)
        print(json.dumps(results[args.model], indent=2))

    # Save results
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOG_DIR / "benchmark.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {LOG_DIR / 'benchmark.json'}")
