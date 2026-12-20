
import csv
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.models.classifiers import (
    build_resnet50,
    build_vit_b16,
    build_convnext_tiny,
)
from src.models.dataset import get_datasets


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

RESULTS_DIR = Path("results/classification")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 8
NUM_CLASSES = 37

MODEL_BUILDERS = {
    "resnet50": build_resnet50,
    "vit_b16": build_vit_b16,
    "convnext_tiny": build_convnext_tiny,
}


def calculate_metrics(y_true, y_pred):
    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)

    for true, pred in zip(y_true, y_pred):
        confusion[true, pred] += 1

    accuracy = np.trace(confusion) / np.sum(confusion)

    precisions = []
    recalls = []
    f1_scores = []

    for class_id in range(NUM_CLASSES):
        tp = confusion[class_id, class_id]
        fp = confusion[:, class_id].sum() - tp
        fn = confusion[class_id, :].sum() - tp

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)

    return {
        "accuracy": accuracy,
        "macro_precision": np.mean(precisions),
        "macro_recall": np.mean(recalls),
        "macro_f1": np.mean(f1_scores),
        "confusion_matrix": confusion,
    }


def evaluate_model(model_name, loader):
    print(f"\nEvaluating {model_name}...")

    checkpoint = RESULTS_DIR / f"{model_name}_best.pth"

    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    model = MODEL_BUILDERS[model_name](
        num_classes=NUM_CLASSES,
        pretrained=False
    )

    model.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True)
    )

    model = model.to(DEVICE)
    model.eval()

    y_true = []
    y_pred = []

    total_inference_time = 0.0
    total_images = 0

    # Warm-up: excluded from inference timing.
    first_images, _ = next(iter(loader))
    with torch.no_grad():
        model(first_images[:1].to(DEVICE))

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)

            start = time.perf_counter()
            outputs = model(images)

            if DEVICE.type == "cuda":
                torch.cuda.synchronize()

            total_inference_time += time.perf_counter() - start

            predictions = outputs.argmax(dim=1)

            y_true.extend(labels.numpy().tolist())
            y_pred.extend(predictions.cpu().numpy().tolist())

            total_images += labels.size(0)

    metrics = calculate_metrics(y_true, y_pred)

    parameter_count = sum(
        parameter.numel() for parameter in model.parameters()
    )

    model_size_mb = checkpoint.stat().st_size / (1024 ** 2)

    average_inference_ms = (
        total_inference_time / total_images
    ) * 1000

    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro Precision: {metrics['macro_precision']:.4f}")
    print(f"Macro Recall: {metrics['macro_recall']:.4f}")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")
    print(f"Parameters: {parameter_count:,}")
    print(f"Checkpoint size: {model_size_mb:.2f} MB")
    print(f"Average inference time: {average_inference_ms:.2f} ms/image")

    # Save confusion matrix.
    confusion_path = RESULTS_DIR / f"{model_name}_val_confusion_matrix.csv"
    np.savetxt(
        confusion_path,
        metrics["confusion_matrix"],
        delimiter=",",
        fmt="%d"
    )

    return {
        "model": model_name,
        "accuracy": metrics["accuracy"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "macro_f1": metrics["macro_f1"],
        "parameters": parameter_count,
        "model_size_mb": model_size_mb,
        "inference_ms_per_image": average_inference_ms,
    }


def main():
    print(f"Device: {DEVICE}")
    print("Evaluation split: VALIDATION ONLY")

    _, val_dataset = get_datasets()

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    results = []

    for model_name in MODEL_BUILDERS:
        results.append(evaluate_model(model_name, val_loader))

    output_path = RESULTS_DIR / "model_comparison_val.csv"

    with open(output_path, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )
        writer.writeheader()
        writer.writerows(results)

    print("\n========== FINAL VALIDATION COMPARISON ==========")

    for result in sorted(
        results,
        key=lambda item: item["accuracy"],
        reverse=True
    ):
        print(
            f"{result['model']:15s} "
            f"Accuracy: {result['accuracy']:.4f} "
            f"Macro-F1: {result['macro_f1']:.4f}"
        )

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
