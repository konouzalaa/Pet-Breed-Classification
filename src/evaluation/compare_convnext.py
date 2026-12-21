
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.models.classifiers import build_convnext_tiny
from src.models.dataset import get_datasets
from src.evaluation.classification_metrics import calculate_metrics


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

RESULTS_DIR = Path("results/classification")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 8
NUM_CLASSES = 37

CHECKPOINTS = {
    "original_convnext": RESULTS_DIR / "convnext_tiny_best.pth",
    "tuned_convnext": RESULTS_DIR / "convnext_tiny_tuned_best.pth",
}


def evaluate_checkpoint(model_name, checkpoint_path, loader):

    print(f"\nEvaluating {model_name}...")
    print(f"Checkpoint: {checkpoint_path}")

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    model = build_convnext_tiny(
        num_classes=NUM_CLASSES,
        pretrained=False
    )

    state_dict = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model = model.to(DEVICE)
    model.eval()

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    y_true = []
    y_pred = []

    total_loss = 0.0
    total_images = 0
    total_inference_time = 0.0

    # Warm-up, excluded from timing.
    first_images, _ = next(iter(loader))

    with torch.no_grad():
        model(first_images[:1].to(DEVICE))

    # Evaluation.
    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)
            labels_device = labels.to(DEVICE)

            start = time.perf_counter()

            outputs = model(images)

            if DEVICE.type == "cuda":
                torch.cuda.synchronize()

            total_inference_time += time.perf_counter() - start

            loss = criterion(outputs, labels_device)

            total_loss += loss.item() * labels.size(0)

            predictions = outputs.argmax(dim=1)

            y_true.extend(labels.numpy().tolist())
            y_pred.extend(predictions.cpu().numpy().tolist())

            total_images += labels.size(0)

    metrics = calculate_metrics(y_true, y_pred)

    average_loss = total_loss / total_images
    average_inference_ms = (
        total_inference_time / total_images
    ) * 1000

    parameters = sum(
        p.numel() for p in model.parameters()
    )

    size_mb = checkpoint_path.stat().st_size / (1024 ** 2)

    confusion_path = (
        RESULTS_DIR / f"{model_name}_val_confusion_matrix.csv"
    )

    np.savetxt(
        confusion_path,
        metrics["confusion_matrix"],
        delimiter=",",
        fmt="%d"
    )

    result = {
        "model": model_name,
        "validation_loss": average_loss,
        "accuracy": metrics["accuracy"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "macro_f1": metrics["macro_f1"],
        "parameters": parameters,
        "checkpoint_size_mb": size_mb,
        "inference_ms_per_image": average_inference_ms,
    }

    print(f"Validation Loss: {average_loss:.4f}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro Precision: {metrics['macro_precision']:.4f}")
    print(f"Macro Recall: {metrics['macro_recall']:.4f}")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")
    print(f"Parameters: {parameters:,}")
    print(f"Checkpoint Size: {size_mb:.2f} MB")
    print(f"Inference: {average_inference_ms:.2f} ms/image")

    del model
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    return result


def main():

    print("=" * 65)
    print("ORIGINAL VS TUNED CONVNEXT-TINY")
    print("=" * 65)

    print(f"Device: {DEVICE}")
    print("Evaluation split: VALIDATION ONLY")

    _, val_dataset = get_datasets()

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print(f"Validation samples: {len(val_dataset)}")

    results = []

    for model_name, checkpoint_path in CHECKPOINTS.items():

        result = evaluate_checkpoint(
            model_name,
            checkpoint_path,
            val_loader
        )

        results.append(result)

    output_path = RESULTS_DIR / "convnext_original_vs_tuned_val.csv"

    with open(output_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 65)
    print("FINAL VALIDATION COMPARISON")
    print("=" * 65)

    for result in sorted(
        results,
        key=lambda x: x["accuracy"],
        reverse=True
    ):

        print(
            f"\n{result['model']}:"
            f"\nAccuracy: {result['accuracy']:.4f}"
            f"\nMacro F1: {result['macro_f1']:.4f}"
            f"\nValidation Loss: {result['validation_loss']:.4f}"
        )

    print(f"\nComparison saved to: {output_path}")


if __name__ == "__main__":
    main()
