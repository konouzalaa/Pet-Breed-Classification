
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.models.classifiers import build_convnext_tiny
from src.models.dataset import PetDataset, val_transform
from src.evaluation.classification_metrics import calculate_metrics


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

RESULTS_DIR = Path("results/classification")
CHECKPOINT = RESULTS_DIR / "convnext_tiny_tuned_best.pth"

BATCH_SIZE = 8
NUM_CLASSES = 37


def main():

    print("=" * 65)
    print("FINAL CONVNEXT-TINY TEST EVALUATION")
    print("=" * 65)

    print(f"Device: {DEVICE}")
    print("Evaluation split: TEST ONLY")

    if not CHECKPOINT.exists():
        raise FileNotFoundError(CHECKPOINT)

    # Load the untouched test split.
    test_dataset = PetDataset("test", val_transform)

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print(f"Test samples: {len(test_dataset)}")

    # Build and load the selected tuned model.
    model = build_convnext_tiny(
        num_classes=NUM_CLASSES,
        pretrained=False
    )

    state_dict = torch.load(
        CHECKPOINT,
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
    first_images, _ = next(iter(test_loader))

    with torch.no_grad():
        model(first_images[:1].to(DEVICE))

    # Evaluate the test set.
    with torch.no_grad():

        for images, labels in test_loader:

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

    test_loss = total_loss / total_images

    inference_ms = (
        total_inference_time / total_images
    ) * 1000

    print("\n========== FINAL TEST RESULTS ==========")

    print(f"Test Loss: {test_loss:.4f}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro Precision: {metrics['macro_precision']:.4f}")
    print(f"Macro Recall: {metrics['macro_recall']:.4f}")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")
    print(f"Inference: {inference_ms:.2f} ms/image")

    # Save test confusion matrix.
    confusion_path = (
        RESULTS_DIR / "convnext_tuned_test_confusion_matrix.csv"
    )

    np.savetxt(
        confusion_path,
        metrics["confusion_matrix"],
        delimiter=",",
        fmt="%d"
    )

    # Save final test metrics.
    result = {
        "model": "tuned_convnext_tiny",
        "test_samples": total_images,
        "test_loss": test_loss,
        "accuracy": metrics["accuracy"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "macro_f1": metrics["macro_f1"],
        "inference_ms_per_image": inference_ms,
    }

    output_path = RESULTS_DIR / "convnext_tuned_test_results.csv"

    with open(output_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=result.keys()
        )

        writer.writeheader()
        writer.writerow(result)

    print(f"\nMetrics saved to: {output_path}")
    print(f"Confusion matrix saved to: {confusion_path}")

    print("\nFINAL TEST EVALUATION COMPLETED.")


if __name__ == "__main__":
    main()
