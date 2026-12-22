
import csv
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.models.classifiers import (
    build_resnet50,
    build_vit_b16,
    build_convnext_tiny,
)
from src.models.dataset import get_datasets


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

RESULTS_DIR = Path("results/classification")
COMPARISON_DIR = RESULTS_DIR / "comparison"

COMPARISON_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 8
NUM_CLASSES = 37

WARMUP_BATCHES = 5
TIMED_BATCHES = 30

MODEL_BUILDERS = {
    "resnet50": build_resnet50,
    "vit_b16": build_vit_b16,
    "convnext_tiny": build_convnext_tiny,
}


# --------------------------------------------------
# METRICS
# --------------------------------------------------

def calculate_metrics(y_true, y_pred):

    confusion = np.zeros(
        (NUM_CLASSES, NUM_CLASSES),
        dtype=np.int64
    )

    for true, pred in zip(y_true, y_pred):
        confusion[true, pred] += 1

    total = confusion.sum()

    accuracy = (
        np.trace(confusion) / total
        if total else 0.0
    )

    precisions = []
    recalls = []
    f1_scores = []

    for class_id in range(NUM_CLASSES):

        tp = confusion[class_id, class_id]

        fp = confusion[:, class_id].sum() - tp
        fn = confusion[class_id, :].sum() - tp

        precision = (
            tp / (tp + fp)
            if tp + fp else 0.0
        )

        recall = (
            tp / (tp + fn)
            if tp + fn else 0.0
        )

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


# --------------------------------------------------
# MODEL INFORMATION
# --------------------------------------------------

def get_parameter_counts(model):

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    return total_parameters, trainable_parameters


def get_training_time(model_name):

    history_path = (
        RESULTS_DIR / f"{model_name}_history.csv"
    )

    if not history_path.exists():
        raise FileNotFoundError(
            f"Training history not found: {history_path}"
        )

    history = pd.read_csv(history_path)

    if "epoch_time_seconds" in history.columns:

        training_time_seconds = (
            history["epoch_time_seconds"].sum()
        )

    elif (
        "train_time_seconds" in history.columns
        and "val_time_seconds" in history.columns
    ):

        training_time_seconds = (
            history["train_time_seconds"].sum()
            + history["val_time_seconds"].sum()
        )

    else:
        raise ValueError(
            f"Cannot identify training time columns in {history_path}"
        )

    return training_time_seconds


def get_model_size(checkpoint_path):

    return (
        checkpoint_path.stat().st_size
        / (1024 ** 2)
    )


# --------------------------------------------------
# INFERENCE TIMING
# --------------------------------------------------

def synchronize_device():

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()


def measure_inference_time(model, loader):

    model.eval()

    batch_times = []
    total_images = 0

    with torch.inference_mode():

        for batch_index, (images, _) in enumerate(loader):

            if batch_index >= WARMUP_BATCHES + TIMED_BATCHES:
                break

            images = images.to(DEVICE)

            # Warm-up batches
            if batch_index < WARMUP_BATCHES:

                _ = model(images)
                synchronize_device()

                continue

            synchronize_device()

            start = time.perf_counter()

            _ = model(images)

            synchronize_device()

            elapsed = time.perf_counter() - start

            batch_times.append(elapsed)
            total_images += images.size(0)

    if not batch_times:
        raise RuntimeError(
            "Insufficient validation batches for inference timing."
        )

    total_time = sum(batch_times)

    average_ms_per_image = (
        total_time / total_images
    ) * 1000

    throughput = total_images / total_time

    return {
        "inference_ms_per_image": average_ms_per_image,
        "inference_images_per_second": throughput,
        "inference_timed_images": total_images,
        "inference_timed_batches": len(batch_times),
    }


# --------------------------------------------------
# VALIDATION EVALUATION
# --------------------------------------------------

def evaluate_model(model_name, loader):

    print("\n" + "=" * 65)
    print(f"EVALUATING {model_name.upper()}")
    print("=" * 65)

    checkpoint_path = (
        RESULTS_DIR / f"{model_name}_best.pth"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    # Build architecture
    model = MODEL_BUILDERS[model_name](
        num_classes=NUM_CLASSES,
        pretrained=False
    )

    # Load best checkpoint
    state_dict = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state_dict)

    model = model.to(DEVICE)
    model.eval()

    # ----------------------------------------------
    # Validation predictions
    # ----------------------------------------------

    y_true = []
    y_pred = []

    with torch.inference_mode():

        for images, labels in loader:

            images = images.to(DEVICE)

            outputs = model(images)

            predictions = outputs.argmax(dim=1)

            y_true.extend(
                labels.cpu().numpy().tolist()
            )

            y_pred.extend(
                predictions.cpu().numpy().tolist()
            )

    metrics = calculate_metrics(y_true, y_pred)

    # ----------------------------------------------
    # Parameter counts
    # ----------------------------------------------

    total_parameters, trainable_parameters = (
        get_parameter_counts(model)
    )

    # ----------------------------------------------
    # Model size
    # ----------------------------------------------

    model_size_mb = get_model_size(
        checkpoint_path
    )

    # ----------------------------------------------
    # Training time
    # ----------------------------------------------

    training_time_seconds = get_training_time(
        model_name
    )

    training_time_minutes = (
        training_time_seconds / 60
    )

    # ----------------------------------------------
    # Inference time
    # ----------------------------------------------

    inference = measure_inference_time(
        model,
        loader
    )

    # ----------------------------------------------
    # Save confusion matrix
    # ----------------------------------------------

    confusion_path = (
        COMPARISON_DIR
        / f"{model_name}_val_confusion_matrix.csv"
    )

    np.savetxt(
        confusion_path,
        metrics["confusion_matrix"],
        delimiter=",",
        fmt="%d"
    )

    # ----------------------------------------------
    # Results
    # ----------------------------------------------

    result = {
        "model": model_name,

        "accuracy": metrics["accuracy"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "macro_f1": metrics["macro_f1"],

        "total_parameters": total_parameters,
        "trainable_parameters": trainable_parameters,

        "model_size_mb": model_size_mb,

        "training_time_seconds": training_time_seconds,
        "training_time_minutes": training_time_minutes,

        **inference,
    }

    # ----------------------------------------------
    # Display
    # ----------------------------------------------

    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro Precision: {metrics['macro_precision']:.4f}")
    print(f"Macro Recall: {metrics['macro_recall']:.4f}")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")

    print(f"\nTotal parameters: {total_parameters:,}")
    print(f"Trainable parameters: {trainable_parameters:,}")

    print(f"Checkpoint size: {model_size_mb:.2f} MB")

    print(
        f"Training time: "
        f"{training_time_minutes:.2f} minutes"
    )

    print(
        f"Inference time: "
        f"{inference['inference_ms_per_image']:.2f} ms/image"
    )

    print(
        f"Inference throughput: "
        f"{inference['inference_images_per_second']:.2f} images/sec"
    )

    print(f"Confusion matrix: {confusion_path}")

    del model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("=" * 65)
    print("ADVANCED CLASSIFIER COMPARISON")
    print("=" * 65)

    print(f"Device: {DEVICE}")
    print(f"Batch size: {BATCH_SIZE}")
    print("Evaluation split: VALIDATION ONLY")

    # Load validation dataset
    print("\nLoading validation dataset...")

    _, val_dataset = get_datasets()

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print(f"Validation samples: {len(val_dataset)}")

    results = []

    # Evaluate all models
    for model_name in MODEL_BUILDERS:

        result = evaluate_model(
            model_name,
            val_loader
        )

        results.append(result)

    # Sort by validation accuracy
    results.sort(
        key=lambda item: (
            item["accuracy"],
            item["macro_f1"],
        ),
        reverse=True
    )

    # Save comparison CSV
    output_path = (
        COMPARISON_DIR / "model_comparison_val.csv"
    )

    with open(output_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    # ----------------------------------------------
    # Final comparison
    # ----------------------------------------------

    print("\n" + "=" * 100)
    print("FINAL VALIDATION COMPARISON")
    print("=" * 100)

    headers = [
        "Model",
        "Accuracy",
        "Macro F1",
        "Parameters",
        "Trainable",
        "Size MB",
        "Train Min",
        "Inference ms/img",
    ]

    print(
        f"{headers[0]:15s}"
        f"{headers[1]:12s}"
        f"{headers[2]:12s}"
        f"{headers[3]:16s}"
        f"{headers[4]:16s}"
        f"{headers[5]:10s}"
        f"{headers[6]:12s}"
        f"{headers[7]:18s}"
    )

    for result in results:

        print(
            f"{result['model']:15s}"
            f"{result['accuracy']:<12.4f}"
            f"{result['macro_f1']:<12.4f}"
            f"{result['total_parameters']:<16,}"
            f"{result['trainable_parameters']:<16,}"
            f"{result['model_size_mb']:<10.2f}"
            f"{result['training_time_minutes']:<12.2f}"
            f"{result['inference_ms_per_image']:<18.2f}"
        )

    best = results[0]

    print("\nBEST CLASSIFIER ON VALIDATION:")
    print(best["model"])

    print(f"\nResults saved to: {output_path}")
    print(f"Comparison directory: {COMPARISON_DIR}")


if __name__ == "__main__":
    main()
