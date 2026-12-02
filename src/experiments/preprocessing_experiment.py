import os
import json
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from tqdm import tqdm

from src.data.load_dataset import load_split
from src.preprocessing.filters import (
    mean_filter,
    gaussian_filter,
    median_filter
)
from src.preprocessing.contrast import (
    histogram_equalization,
    contrast_stretching
)
from src.preprocessing.normalization import intensity_normalization
from src.preprocessing.resizing import resize_image
from src.features.handcrafted_features import extract_handcrafted_features
from src.classification.knn import predict_all  # fallback for non-euclidean metrics

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


RESULTS_DIR = "results/preprocessing"
RESULTS_CSV = os.path.join(RESULTS_DIR, "preprocessing_results.csv")
os.makedirs(RESULTS_DIR, exist_ok=True)

HOG_TYPE = "pooled"
KERNEL_SIZE = 3
KNN_K = 1
KNN_METRIC = "euclidean"

# Parallelism for feature extraction. Kept conservative for laptops:
# each worker is a separate process with its own memory. Raise gradually
# (watch RAM in Task Manager / Activity Monitor). Use 1 to disable parallelism.
N_JOBS = int(os.environ.get("N_JOBS", max(1, min(2, (os.cpu_count() or 2) // 2))))
# Images per task: fewer, larger tasks mean less pickling overhead and memory churn
CHUNK_SIZE = 64
# kNN batch size: distance matrix is batch x n_train floats, keep it small
KNN_BATCH = 256
# Smoke test: set env var MAX_IMAGES=200 to run on a small subset first
MAX_IMAGES = int(os.environ.get("MAX_IMAGES", 0))
if MAX_IMAGES:
    # Never mix smoke-test numbers with real results
    RESULTS_DIR = "results/preprocessing_smoke"
    RESULTS_CSV = os.path.join(RESULTS_DIR, "preprocessing_results.csv")
    os.makedirs(RESULTS_DIR, exist_ok=True)
# Resume from an existing results CSV instead of recomputing finished configs
RESUME = True

# Baseline configuration
BASELINE = {
    "filtering": "none",
    "contrast": "none",
    "normalization": False,
    "resolution": (64, 64)
}


# --------------------------------------------------------------------------
# Preprocessing + feature extraction
# --------------------------------------------------------------------------
# Fast, vectorized replicas of src/preprocessing/filters.py (which must stay
# untouched). Same zero padding, same neighbourhoods, same truncation to the
# image dtype. The originals are imported above and used ONLY to verify these
# at startup (set VERIFY_N=0 to skip).
VERIFY_N = int(os.environ.get("VERIFY_N", 3))
GAUSSIAN_WEIGHTS = ((1, 2, 1), (2, 4, 2), (1, 2, 1))  # sum = 16


def _pad_zero(image, p):
    if image.ndim == 2:
        return np.pad(image, p, mode="constant")
    return np.pad(image, ((p, p), (p, p), (0, 0)), mode="constant")


def _window_sum(image, k, weights=None):
    """Sum (optionally weighted) of every k x k zero-padded neighbourhood."""
    p = k // 2
    padded = _pad_zero(image, p)
    h, w = image.shape[:2]
    is_int = np.issubdtype(image.dtype, np.integer)
    acc_dtype = np.int64 if is_int else np.float64
    acc = np.zeros(image.shape, dtype=acc_dtype)
    for di in range(k):
        for dj in range(k):
            window = padded[di:di + h, dj:dj + w]
            if weights is None:
                acc += window
            else:
                # dtype= avoids uint8 overflow when multiplying by the weight
                acc += np.multiply(window, weights[di][dj], dtype=acc_dtype)
    return acc


def fast_mean_filter(image, kernel_size):
    total = _window_sum(image, kernel_size)
    n = kernel_size * kernel_size
    if np.issubdtype(image.dtype, np.integer):
        # Original assigns float mean into an integer array -> truncation.
        # For non-negative values that equals floor division.
        return (total // n).astype(image.dtype)
    return (total / n).astype(image.dtype)


def fast_gaussian_filter(image):
    total = _window_sum(image, 3, GAUSSIAN_WEIGHTS)
    if np.issubdtype(image.dtype, np.integer):
        # Weights are multiples of 1/16, so the original float32 math is exact
        # and truncation equals integer division by 16.
        return (total // 16).astype(image.dtype)
    return (total / 16).astype(image.dtype)


def fast_median_filter(image, kernel_size):
    p = kernel_size // 2
    padded = _pad_zero(image, p)
    h, w = image.shape[:2]
    n = kernel_size * kernel_size
    # Neighbourhood values along the LAST axis so partition is contiguous
    stack = np.stack(
        [padded[di:di + h, dj:dj + w]
         for di in range(kernel_size) for dj in range(kernel_size)],
        axis=-1
    )
    if n % 2 == 1:
        return np.partition(stack, n // 2, axis=-1)[..., n // 2]
    return np.median(stack, axis=-1).astype(image.dtype)


def verify_fast_filters(sample_images):
    """Check the fast filters are bit-identical to the original ones."""
    rng = np.random.default_rng(0)
    cases = [
        ("random gray 40x50", rng.integers(0, 256, (40, 50), dtype=np.uint8)),
        ("random rgb 30x40", rng.integers(0, 256, (30, 40, 3), dtype=np.uint8)),
        ("all-255 rgb 20x20", np.full((20, 20, 3), 255, dtype=np.uint8)),
    ]
    for i, img in enumerate(sample_images):
        cases.append((f"real image {i} (100x100 crop)", img[:100, :100]))

    filters = [
        ("mean", lambda im: mean_filter(im, KERNEL_SIZE),
         lambda im: fast_mean_filter(im, KERNEL_SIZE)),
        ("gaussian", gaussian_filter, fast_gaussian_filter),
        ("median", lambda im: median_filter(im, KERNEL_SIZE),
         lambda im: fast_median_filter(im, KERNEL_SIZE)),
    ]

    print("Verifying fast filters against originals...")
    for case_name, img in cases:
        for name, original, fast in filters:
            ref, out = original(img), fast(img)
            same = (ref.dtype == out.dtype and ref.shape == out.shape
                    and np.array_equal(ref, out))
            if not same:
                diff = int(np.abs(ref.astype(int) - out.astype(int)).max())
                raise RuntimeError(
                    f"Fast {name} filter differs from original on "
                    f"'{case_name}' (max abs diff {diff}). Aborting."
                )
    print(f"  OK: {len(cases)} test images x 3 filters are identical.\n")


def apply_preprocessing(image, config):
    # Filtering (fast replicas of the functions in src/preprocessing/filters.py)
    if config["filtering"] == "mean":
        image = fast_mean_filter(image, KERNEL_SIZE)
    elif config["filtering"] == "gaussian":
        image = fast_gaussian_filter(image)
    elif config["filtering"] == "median":
        image = fast_median_filter(image, KERNEL_SIZE)

    # Contrast enhancement
    if config["contrast"] == "equalization":
        image = histogram_equalization(image)
    elif config["contrast"] == "stretching":
        image = contrast_stretching(image)

    # Intensity normalization
    if config["normalization"]:
        image = intensity_normalization(image)

    # Resizing
    image = resize_image(image, config["resolution"])

    return image


def _extract_one(image, config):
    """Top-level function so joblib workers can pickle it."""
    try:
        # Avoid CPU oversubscription: one process per core, one thread each
        import cv2
        cv2.setNumThreads(0)
    except Exception:
        pass

    processed = apply_preprocessing(image, config)
    return extract_handcrafted_features(processed, hog_type=HOG_TYPE)["all"]


def _extract_chunk(chunk, config):
    return [_extract_one(img, config) for img in chunk]


def extract_features(images, config, desc=""):
    """Extract features. Returns (features, wall_clock_seconds)."""
    start = time.perf_counter()
    features = []

    if N_JOBS == 1:
        # Plain sequential path: lowest memory, safest
        for img in tqdm(images, desc=desc, unit="img", leave=False):
            features.append(_extract_one(img, config))
    else:
        chunks = [images[i:i + CHUNK_SIZE] for i in range(0, len(images), CHUNK_SIZE)]
        with Parallel(n_jobs=N_JOBS, pre_dispatch=N_JOBS) as parallel:
            # Process a few chunks at a time so memory stays bounded
            with tqdm(total=len(images), desc=desc, unit="img", leave=False) as bar:
                for i in range(0, len(chunks), N_JOBS):
                    group = chunks[i:i + N_JOBS]
                    out = parallel(delayed(_extract_chunk)(c, config) for c in group)
                    for chunk_feats in out:
                        features.extend(chunk_feats)
                    bar.update(sum(len(c) for c in group))

    elapsed = time.perf_counter() - start
    return np.asarray(features, dtype=np.float32), elapsed


# --------------------------------------------------------------------------
# kNN (GPU if available, vectorized otherwise)
# --------------------------------------------------------------------------
def knn_predict(X_train, y_train, X_val, k=1, metric="euclidean", batch_size=KNN_BATCH):
    if metric != "euclidean":
        return predict_all(X_train, y_train, X_val, k=k, metric=metric)

    # Encode labels so strings work too
    classes, y_idx = np.unique(np.asarray(y_train), return_inverse=True)

    if HAS_TORCH:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        Xt = torch.from_numpy(np.ascontiguousarray(X_train, dtype=np.float32)).to(device)
        yt = torch.from_numpy(y_idx).to(device)
        n_classes = len(classes)

        preds = []
        with torch.no_grad():
            for i in range(0, len(X_val), batch_size):
                xb = torch.from_numpy(
                    np.ascontiguousarray(X_val[i:i + batch_size], dtype=np.float32)
                ).to(device)
                dist = torch.cdist(xb, Xt)

                if k == 1:
                    pred = yt[dist.argmin(dim=1)]
                else:
                    nn_idx = dist.topk(k, dim=1, largest=False).indices
                    votes = torch.nn.functional.one_hot(
                        yt[nn_idx], n_classes
                    ).sum(dim=1)
                    pred = votes.argmax(dim=1)
                preds.append(pred)

        return classes[torch.cat(preds).cpu().numpy()]

    # NumPy fallback (still vectorized, batched to limit memory)
    Xt = np.asarray(X_train, dtype=np.float32)
    t_sq = (Xt ** 2).sum(axis=1)
    preds = []
    for i in range(0, len(X_val), batch_size):
        xb = np.asarray(X_val[i:i + batch_size], dtype=np.float32)
        dist = (xb ** 2).sum(axis=1)[:, None] - 2 * xb @ Xt.T + t_sq[None, :]
        if k == 1:
            preds.append(y_idx[dist.argmin(axis=1)])
        else:
            nn_idx = np.argpartition(dist, k - 1, axis=1)[:, :k]
            votes = np.apply_along_axis(
                np.bincount, 1, y_idx[nn_idx], minlength=len(classes)
            )
            preds.append(votes.argmax(axis=1))
    return classes[np.concatenate(preds)]


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------
def evaluate_configuration(X_train_images, y_train, X_val_images, y_val, config):
    X_train, train_time = extract_features(X_train_images, config, desc="  train feats")
    X_val, val_time = extract_features(X_val_images, config, desc="  val feats")
    print(f"  extraction: train {train_time:.1f}s | val {val_time:.1f}s")

    # Fit standardization on TRAIN only
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)

    t0 = time.perf_counter()
    predictions = knn_predict(X_train, y_train, X_val, k=KNN_K, metric=KNN_METRIC)
    knn_time = time.perf_counter() - t0
    print(f"  kNN: {knn_time:.2f}s")

    accuracy = accuracy_score(y_val, predictions)

    total_images = len(X_train_images) + len(X_val_images)
    extraction_time = train_time + val_time

    return {
        "filtering": config["filtering"],
        "contrast": config["contrast"],
        "normalization": config["normalization"],
        "resolution": f"{config['resolution'][0]}x{config['resolution'][1]}",
        "feature_count": X_train.shape[1],
        "val_accuracy": accuracy,
        "train_extraction_time": train_time,
        "val_extraction_time": val_time,
        # NOTE: wall-clock time with parallel extraction (N_JOBS workers)
        "extraction_time_per_image": extraction_time / total_images,
        "knn_time": knn_time,
        "n_jobs": N_JOBS
    }


def config_key(config):
    res = config["resolution"]
    res_str = res if isinstance(res, str) else f"{res[0]}x{res[1]}"
    return (
        config["filtering"],
        config["contrast"],
        bool(config["normalization"]),
        res_str
    )


def load_previous_results():
    """Load finished configs from CSV so an interrupted run can resume."""
    cache, rows = {}, []
    if RESUME and os.path.exists(RESULTS_CSV):
        df = pd.read_csv(RESULTS_CSV)
        for row in df.to_dict("records"):
            key = config_key(row)
            cache[key] = row
            rows.append(row)
        print(f"Resumed {len(cache)} finished configuration(s) from {RESULTS_CSV}")
    return cache, rows


def run_experiment():
    print("Loading dataset splits...")
    if HAS_TORCH and torch.cuda.is_available():
        print(f"kNN device: GPU ({torch.cuda.get_device_name(0)})")
    else:
        print("kNN device: CPU (vectorized)")

    _, y_train, train_images = load_split("train")
    _, y_val, val_images = load_split("val")

    y_train = np.asarray(y_train)
    y_val = np.asarray(y_val)

    if MAX_IMAGES:
        print(f"SMOKE TEST: using only {MAX_IMAGES} train / {MAX_IMAGES // 4 or 1} val images")
        train_images, y_train = train_images[:MAX_IMAGES], y_train[:MAX_IMAGES]
        n_val = MAX_IMAGES // 4 or 1
        val_images, y_val = val_images[:n_val], y_val[:n_val]

    if VERIFY_N:
        verify_fast_filters(val_images[:VERIFY_N])

    print(f"N_JOBS={N_JOBS}, chunk={CHUNK_SIZE}, kNN batch={KNN_BATCH}")
    print(f"Train: {len(train_images)} images | Val: {len(val_images)} images")

    # One-factor-at-a-time configurations
    experiments = {
        "filtering": [
            {**BASELINE, "filtering": "none"},
            {**BASELINE, "filtering": "mean"},
            {**BASELINE, "filtering": "gaussian"},
            {**BASELINE, "filtering": "median"}
        ],
        "contrast": [
            {**BASELINE, "contrast": "none"},
            {**BASELINE, "contrast": "equalization"},
            {**BASELINE, "contrast": "stretching"}
        ],
        "normalization": [
            {**BASELINE, "normalization": False},
            {**BASELINE, "normalization": True}
        ],
        "resolution": [
            {**BASELINE, "resolution": (64, 64)},
            {**BASELINE, "resolution": (96, 96)},
            {**BASELINE, "resolution": (128, 128)}
        ]
    }

    # Unique configs to run (baseline is shared), +1 for the combined config
    unique_keys = {config_key(c) for group in experiments.values() for c in group}
    total_configs = len(unique_keys) + 1

    results_cache, results = load_previous_results()
    run_counter = {"done": len(results_cache)}
    experiment_start = time.perf_counter()

    def evaluate(config):
        key = config_key(config)

        if key not in results_cache:
            run_counter["done"] += 1
            elapsed = time.perf_counter() - experiment_start
            print(
                f"\n[{run_counter['done']}/{total_configs}] "
                f"(elapsed {elapsed / 60:.1f} min) Evaluating: {config}"
            )

            result = evaluate_configuration(
                train_images, y_train, val_images, y_val, config
            )

            results_cache[key] = result
            results.append(result)

            # Save progress after every new configuration
            pd.DataFrame(results).to_csv(RESULTS_CSV, index=False)

            print(f"  Validation accuracy: {result['val_accuracy']:.4f}")
        else:
            print(f"\nSkipping (already done): {config}")

        return results_cache[key]

    # Run individual comparisons
    best_settings = {}

    for experiment_name, configurations in experiments.items():
        print(f"\n\n===== {experiment_name.upper()} EXPERIMENT =====")

        experiment_results = []

        for config in configurations:
            result = evaluate(config)
            experiment_results.append((config, result))

        best_config, best_result = max(
            experiment_results,
            key=lambda item: item[1]["val_accuracy"]
        )

        best_settings[experiment_name] = best_config

        print(f"\nBest {experiment_name}: {best_config[experiment_name]}")
        print(f"Validation accuracy: {best_result['val_accuracy']:.4f}")

    # Combine individually selected settings
    combined_config = {
        "filtering": best_settings["filtering"]["filtering"],
        "contrast": best_settings["contrast"]["contrast"],
        "normalization": best_settings["normalization"]["normalization"],
        "resolution": best_settings["resolution"]["resolution"]
    }

    print("\n\n===== COMBINED CONFIGURATION =====")
    print(combined_config)

    combined_result = evaluate(combined_config)

    print(f"Combined validation accuracy: {combined_result['val_accuracy']:.4f}")

    # Save selected configuration
    saved_config = {
        **combined_config,
        "resolution": list(combined_config["resolution"]),
        "hog_type": HOG_TYPE,
        "knn_k": KNN_K,
        "distance_metric": KNN_METRIC
    }

    with open(os.path.join(RESULTS_DIR, "best_preprocessing_config.json"), "w") as file:
        json.dump(saved_config, file, indent=4)

    total = time.perf_counter() - experiment_start
    print(f"\nExperiment completed in {total / 60:.1f} min.")
    print(f"Results saved in: {RESULTS_DIR}")


if __name__ == "__main__":
    run_experiment()