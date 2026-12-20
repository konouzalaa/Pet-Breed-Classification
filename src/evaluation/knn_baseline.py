
import time
import csv
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

FEATURE_DIR = Path("data/features")
RESULT_DIR = Path("results/classification")

RESULT_DIR.mkdir(parents=True, exist_ok=True)

K_VALUES = [3, 5, 9, 15]
DISTANCE_METRICS = ["euclidean", "cosine"]

# Existing saved feature matrices only.
FEATURE_SETS = {
    "Handcrafted": (
        "handcrafted_all_train.npy",
        "handcrafted_all_val.npy",
        "handcrafted_train_labels.npy",
        "handcrafted_val_labels.npy",
    ),
    "ViT": (
        "vit_train.npy",
        "vit_val.npy",
        "vit_train_labels.npy",
        "vit_val_labels.npy",
    ),
    "BoVW_100": (
        "bovw_100_train.npy",
        "bovw_100_val.npy",
        "bovw_100_train_labels.npy",
        "bovw_100_val_labels.npy",
    ),
    "BoVW_200": (
        "bovw_200_train.npy",
        "bovw_200_val.npy",
        "bovw_200_train_labels.npy",
        "bovw_200_val_labels.npy",
    ),
    "BoVW_500": (
        "bovw_500_train.npy",
        "bovw_500_val.npy",
        "bovw_500_train_labels.npy",
        "bovw_500_val_labels.npy",
    ),
    "ALL_100": (
        "all_100_train.npy",
        "all_100_val.npy",
        "all_100_train_labels.npy",
        "all_100_val_labels.npy",
    ),
    "ALL_200": (
        "all_200_train.npy",
        "all_200_val.npy",
        "all_200_train_labels.npy",
        "all_200_val_labels.npy",
    ),
    "ALL_500": (
        "all_500_train.npy",
        "all_500_val.npy",
        "all_500_train_labels.npy",
        "all_500_val_labels.npy",
    ),
}


def load_feature_set(name, files):
    train_file, val_file, train_labels_file, val_labels_file = files

    X_train = np.load(FEATURE_DIR / train_file)
    X_val = np.load(FEATURE_DIR / val_file)

    y_train = np.load(FEATURE_DIR / train_labels_file).ravel()
    y_val = np.load(FEATURE_DIR / val_labels_file).ravel()

    if X_train.ndim != 2 or X_val.ndim != 2:
        raise ValueError(f"{name}: feature matrices must be 2D")

    if X_train.shape[1] != X_val.shape[1]:
        raise ValueError(f"{name}: TRAIN and VAL feature dimensions differ")

    if len(X_train) != len(y_train) or len(X_val) != len(y_val):
        raise ValueError(f"{name}: feature and label counts differ")

    return X_train, X_val, y_train, y_val


def predict_from_distances(distances, y_train, k):
    # Sort nearest neighbours first.
    nearest_indices = np.argsort(distances, kind="stable")[:k]
    nearest_labels = y_train[nearest_indices]

    classes, counts = np.unique(nearest_labels, return_counts=True)
    tied_classes = classes[counts == counts.max()]

    # Resolve voting ties using the closest neighbour.
    for label in nearest_labels:
        if label in tied_classes:
            return label


def evaluate_configuration(
    X_train, X_val, y_train, y_val, k, metric
):
    predictions = np.empty(len(X_val), dtype=y_train.dtype)

    start_time = time.perf_counter()

    # Process validation samples in small batches to limit RAM usage.
    batch_size = 32

    for start in range(0, len(X_val), batch_size):
        end = min(start + batch_size, len(X_val))

        distances = cdist(
            X_val[start:end],
            X_train,
            metric=metric,
        )

        for i in range(len(distances)):
            predictions[start + i] = predict_from_distances(
                distances[i], y_train, k
            )

    elapsed = time.perf_counter() - start_time

    return {
        "accuracy": accuracy_score(y_val, predictions),
        "macro_precision": precision_score(
            y_val, predictions, average="macro", zero_division=0
        ),
        "macro_recall": recall_score(
            y_val, predictions, average="macro", zero_division=0
        ),
        "macro_f1": f1_score(
            y_val, predictions, average="macro", zero_division=0
        ),
        "inference_ms_per_image": elapsed / len(X_val) * 1000,
    }


def main():
    all_results = []

    print("=" * 65)
    print("MILESTONE 1 - KNN VALIDATION BASELINE")
    print("Using saved TRAIN and VAL feature matrices only")
    print("=" * 65)

    for name, files in FEATURE_SETS.items():
        print(f"\nLoading {name}...")

        X_train, X_val, y_train, y_val = load_feature_set(
            name, files
        )

        print(
            f"TRAIN: {X_train.shape} | "
            f"VAL: {X_val.shape}"
        )

        for metric in DISTANCE_METRICS:
            for k in K_VALUES:
                print(f"  Evaluating k={k}, metric={metric}...")

                metrics = evaluate_configuration(
                    X_train,
                    X_val,
                    y_train,
                    y_val,
                    k,
                    metric,
                )

                result = {
                    "feature_set": name,
                    "k": k,
                    "distance_metric": metric,
                    "feature_count": X_train.shape[1],
                    **metrics,
                }

                all_results.append(result)

                print(
                    f"    Accuracy: {metrics['accuracy']:.4f} | "
                    f"Macro-F1: {metrics['macro_f1']:.4f}"
                )

        del X_train, X_val, y_train, y_val

    # Sort by validation accuracy, then macro-F1.
    all_results.sort(
        key=lambda x: (x["accuracy"], x["macro_f1"]),
        reverse=True,
    )

    output_file = RESULT_DIR / "knn_baseline_val.csv"

    with open(output_file, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=all_results[0].keys()
        )
        writer.writeheader()
        writer.writerows(all_results)

    print("\n" + "=" * 65)
    print("TOP 10 KNN CONFIGURATIONS")
    print("=" * 65)

    for rank, result in enumerate(all_results[:10], start=1):
        print(
            f"{rank}. {result['feature_set']} | "
            f"k={result['k']} | "
            f"{result['distance_metric']} | "
            f"Accuracy={result['accuracy']:.4f} | "
            f"Macro-F1={result['macro_f1']:.4f} | "
            f"Time={result['inference_ms_per_image']:.2f} ms/image"
        )

    best = all_results[0]

    print("\nBEST VALIDATION CONFIGURATION")
    print(f"Feature set: {best['feature_set']}")
    print(f"k: {best['k']}")
    print(f"Distance: {best['distance_metric']}")
    print(f"Accuracy: {best['accuracy']:.4f}")
    print(f"Macro-F1: {best['macro_f1']:.4f}")
    print(
        f"Inference time: "
        f"{best['inference_ms_per_image']:.2f} ms/image"
    )

    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
