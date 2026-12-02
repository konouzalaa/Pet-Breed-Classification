"""
Descriptor parameter search: accuracy vs. cost.

Put in src/experiments/ and run from the project root:
    python -m src.experiments.descriptor_experiment
Smoke test first (small subset, separate output folder):
    MAX_IMAGES=200 python -m src.experiments.descriptor_experiment

Strategy
  Stage 1  Each family (colour, lbp, glcm, hog) is searched ALONE over a small
           discrete grid. Its feature block is cached to disk, and we record
           accuracy, feature count and extraction cost (ms/image).
  Stage 2  Keep each family's Pareto-optimal candidates and search every
           combination exactly. Euclidean distance on concatenated, standardized
           features is the sum of per-block squared distances, so a combination
           costs one matrix sum, no re-extraction.
  Report   Pareto front (accuracy vs time vs feature count), the best-accuracy
           config, and a recommended config: the cheapest one whose accuracy is
           within TOLERANCE_SE standard errors of the best.

Your files in src/features are NOT modified. Colour, LBP and GLCM have
hard-coded parameters there, so this script contains parameterised replicas that
are verified bit-identical to your functions at your current defaults.
HOG is already parameterised and is called directly.
"""
import os
import json
import time
import hashlib
import itertools
import functools

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from src.data.load_dataset import load_split
from src.features.colour_features import (
    colour_features, calculate_statistics, calculate_feature_histogram
)
from src.features.lbp import lbp_features
from src.features.glcm import glcm_features, calculate_glcm_statistics
from src.features.hog import hog_features, pooled_hog_features

# NOTE: deliberately NOT importing src.preprocessing.resizing or
# src.experiments.preprocessing_experiment. resizing.py loads and resizes the
# whole dataset (~7,300 images, several GB) at import time, and every worker
# process would repeat that. Preprocessing is re-implemented below instead.
from src.preprocessing.filters import mean_filter, gaussian_filter, median_filter
from src.preprocessing.contrast import histogram_equalization, contrast_stretching
from src.preprocessing.normalization import intensity_normalization


# ==========================================================================
# Settings
# ==========================================================================
PREPROC_CONFIG = "results/preprocessing/best_preprocessing_config.json"

N_JOBS = int(os.environ.get("N_JOBS", max(1, min(2, (os.cpu_count() or 2) // 2))))
CHUNK_SIZE = 64
MAX_IMAGES = int(os.environ.get("MAX_IMAGES", 0))   # smoke test subset
TIME_SAMPLE = 100          # images used to time each extractor (sequential)
TOP_PER_FAMILY = 5         # Pareto finalists kept per family (0 = keep all)
TOLERANCE_SE = 1.0         # "recommended" = cheapest within this many SEs of best
ALLOW_DROP_FAMILY = False  # also consider combinations that omit a whole family

RESULTS_DIR = "results/descriptors_smoke" if MAX_IMAGES else "results/descriptors"
CACHE_DIR = os.path.join(RESULTS_DIR, "cache")
os.makedirs(CACHE_DIR, exist_ok=True)

# Discrete search grids (log-spaced where it makes sense). Edit freely.
# Your current defaults are included: colour (16,16), lbp (8,1)+2x2,
# glcm d=1 with 4 angles, HOG cell 8 / 9 bins / block 2 / pool 2.
SPACE = {
    "colour": {
        "rgb_bins": [8, 16, 32, 64, 96, 128, 192, 256],
        "hue_bins": [8, 16, 32, 64, 96, 128, 192, 256]
    },
    "lbp": {
        "pr": [
            (8, 1), (8, 2), (8, 3),
            (12, 2), (12, 3),
            (16, 2), (16, 3), (16, 4),
            (24, 3), (24, 4),
        ],
        "grid": [
            (1, 1),
            (2, 2),
            (3, 3),
            (4, 4),
            (2, 3),
            (3, 4),
        ],
    },    
    "glcm": {
        "distances": [
            (1,),
            (2,),
            (3,),
            (4,),
            (1, 2),
            (1, 3),
            (1, 2, 3),
            (1, 2, 3, 4),
        ],
        "angles": [
            (0,),
            (45,),
            (90,),
            (135,),
            (0, 90),
            (45, 135),
            (0, 45, 90),
            (0, 45, 90, 135),
        ],
    },   # degrees
     "hog": {
        "cell": [4, 6, 8, 12, 16, 24],
        "bins": [6, 9, 12, 18],
        "block": [2, 3, 4],
        "pool": [None, 1, 2, 3, 4, 6],
    },
}
FAMILIES = list(SPACE)
IMG_SIDE = 96  # overwritten from the preprocessing config at start-up


# ==========================================================================
# Preprocessing (same pipeline as the preprocessing experiment)
# Vectorised replicas of src/preprocessing/filters.py, verified against the
# originals at start-up. KERNEL_SIZE matches the preprocessing experiment.
# ==========================================================================
KERNEL_SIZE = 3
GAUSSIAN_WEIGHTS = ((1, 2, 1), (2, 4, 2), (1, 2, 1))


def _pad_zero(image, p):
    if image.ndim == 2:
        return np.pad(image, p, mode="constant")
    return np.pad(image, ((p, p), (p, p), (0, 0)), mode="constant")


def _window_sum(image, k, weights=None):
    p = k // 2
    padded = _pad_zero(image, p)
    h, w = image.shape[:2]
    acc_dtype = np.int64 if np.issubdtype(image.dtype, np.integer) else np.float64
    acc = np.zeros(image.shape, dtype=acc_dtype)
    for di in range(k):
        for dj in range(k):
            window = padded[di:di + h, dj:dj + w]
            if weights is None:
                acc += window
            else:
                acc += np.multiply(window, weights[di][dj], dtype=acc_dtype)
    return acc


def fast_mean_filter(image, kernel_size):
    total, n = _window_sum(image, kernel_size), kernel_size * kernel_size
    if np.issubdtype(image.dtype, np.integer):
        return (total // n).astype(image.dtype)
    return (total / n).astype(image.dtype)


def fast_gaussian_filter(image):
    total = _window_sum(image, 3, GAUSSIAN_WEIGHTS)
    if np.issubdtype(image.dtype, np.integer):
        return (total // 16).astype(image.dtype)
    return (total / 16).astype(image.dtype)


def fast_median_filter(image, kernel_size):
    p, n = kernel_size // 2, kernel_size * kernel_size
    padded = _pad_zero(image, p)
    h, w = image.shape[:2]
    stack = np.stack([padded[di:di + h, dj:dj + w]
                      for di in range(kernel_size) for dj in range(kernel_size)], axis=-1)
    if n % 2 == 1:
        return np.partition(stack, n // 2, axis=-1)[..., n // 2]
    return np.median(stack, axis=-1).astype(image.dtype)


def apply_preprocessing(image, config):
    if config["filtering"] == "mean":
        image = fast_mean_filter(image, KERNEL_SIZE)
    elif config["filtering"] == "gaussian":
        image = fast_gaussian_filter(image)
    elif config["filtering"] == "median":
        image = fast_median_filter(image, KERNEL_SIZE)

    if config["contrast"] == "equalization":
        image = histogram_equalization(image)
    elif config["contrast"] == "stretching":
        image = contrast_stretching(image)

    if config["normalization"]:
        image = intensity_normalization(image)

    return cv2.resize(image, tuple(config["resolution"]))  # = resize_image()


def verify_fast_filters(sample_images):
    """Fast filters must be bit-identical to src/preprocessing/filters.py."""
    rng = np.random.default_rng(0)
    cases = [rng.integers(0, 256, (30, 40, 3), dtype=np.uint8),
             np.full((20, 20, 3), 255, dtype=np.uint8)]
    cases += [img[:80, :80] for img in sample_images]
    pairs = [("mean", lambda i: mean_filter(i, KERNEL_SIZE),
              lambda i: fast_mean_filter(i, KERNEL_SIZE)),
             ("gaussian", gaussian_filter, fast_gaussian_filter),
             ("median", lambda i: median_filter(i, KERNEL_SIZE),
              lambda i: fast_median_filter(i, KERNEL_SIZE))]
    print("Verifying fast filters against src/preprocessing/filters.py...")
    for img in cases:
        for name, original, fast in pairs:
            if not np.array_equal(original(img), fast(img)):
                raise SystemExit(f"Fast {name} filter differs from the original. Aborting.")
    print(f"  OK: identical on {len(cases)} test images\n")


# ==========================================================================
# Parameterised replicas of src/features (verified against the originals)
# ==========================================================================
def colour_block(image, rgb_bins, hue_bins):
    """colour_features() with configurable histogram bins."""
    features = list(calculate_statistics(image))            # 24 values, unchanged
    for channel in cv2.split(image):
        hist = calculate_feature_histogram(channel, rgb_bins, (0, 256))
        features.extend(hist / channel.size)
    hue = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)[:, :, 0]
    features.extend(calculate_feature_histogram(hue, hue_bins, (0, 180)) / hue.size)
    return np.array(features, dtype=np.float64)


@functools.lru_cache(maxsize=None)
def _uniform_codes(P):
    """Sorted codes whose circular bit pattern has <= 2 transitions."""
    mask = (1 << P) - 1
    codes = {0, mask}
    for n in range(1, P):
        run = (1 << n) - 1
        for r in range(P):
            codes.add(((run << r) | (run >> (P - r))) & mask)
    return np.array(sorted(codes), dtype=np.int64)


@functools.lru_cache(maxsize=None)
def _lbp_offsets(P, R):
    """P sample points on a circle of radius R, clockwise from top-left,
    rounded to the nearest pixel. For P=8, R=1 this is exactly your 3x3 ring."""
    offsets = []
    for p in range(P):
        t = -np.pi / 4 + 2 * np.pi * p / P
        offsets.append((int(np.rint(-R * np.cos(t))), int(np.rint(R * np.sin(t)))))
    return tuple(offsets)


def lbp_block(image, P, R, grid):
    """lbp_features() with configurable neighbours, radius and grid.
    Uniform mapping has P*(P-1)+3 bins (59 for P=8), same labelling as yours."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    centre = gray[R:h - R, R:w - R]
    code = np.zeros(centre.shape, dtype=np.int64)
    for p, (di, dj) in enumerate(_lbp_offsets(P, R)):
        neighbour = gray[R + di:h - R + di, R + dj:w - R + dj]
        code |= (neighbour >= centre).astype(np.int64) << p

    uniform = _uniform_codes(P)
    idx = np.minimum(np.searchsorted(uniform, code), len(uniform) - 1)
    label = np.where(uniform[idx] == code, idx, len(uniform))
    n_bins = len(uniform) + 1

    def hist(region):
        return np.bincount(region.ravel(), minlength=n_bins) / region.size

    features = [hist(label)]
    if tuple(grid) != (1, 1):
        for row in np.array_split(label, grid[0], axis=0):
            for cell in np.array_split(row, grid[1], axis=1):
                features.append(hist(cell))
    return np.concatenate(features).astype(np.float64)


_ANGLE_OFFSETS = {0: (0, 1), 45: (-1, 1), 90: (-1, 0), 135: (-1, -1)}


def _glcm_matrix(quantized, distance, angle, levels=16):
    """Same as glcm.calculate_glcm but the offset is scaled by the distance
    (your version has a TODO and always uses distance 1)."""
    dy, dx = _ANGLE_OFFSETS[angle]
    dy, dx = dy * distance, dx * distance
    height, width = quantized.shape
    rows_1, rows_2 = ((slice(0, height - dy), slice(dy, height)) if dy >= 0
                      else (slice(-dy, height), slice(0, height + dy)))
    cols_1, cols_2 = ((slice(0, width - dx), slice(dx, width)) if dx >= 0
                      else (slice(-dx, width), slice(0, width + dx)))
    first, second = quantized[rows_1, cols_1], quantized[rows_2, cols_2]
    counts = np.bincount((first * levels + second).ravel(),
                         minlength=levels * levels).reshape(levels, levels)
    glcm = counts.astype(np.float64)
    glcm = glcm + glcm.T
    total = glcm.sum()
    return glcm / total if total > 0 else glcm


def glcm_block(image, distances, angles, levels=16):
    """glcm_features() with configurable distances and angles (degrees)."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    quantized = (gray.astype(np.int32) * levels) // 256
    features = []
    for distance in distances:
        for angle in angles:
            features.extend(calculate_glcm_statistics(
                _glcm_matrix(quantized, distance, angle, levels)))
    return np.array(features, dtype=np.float64)


# ==========================================================================
# ADAPTERS: search parameters -> descriptor calls
# ==========================================================================
def extract_colour(image, p):
    return colour_block(image, p["rgb_bins"], p["hue_bins"])


def extract_lbp(image, p):
    neighbours, radius = p["pr"]
    return lbp_block(image, neighbours, radius, tuple(p["grid"]))


def extract_glcm(image, p):
    return glcm_block(image, tuple(p["distances"]), tuple(p["angles"]))


def extract_hog(image, p):
    if p["pool"] is None:
        return hog_features(image, cell_size=p["cell"], bins=p["bins"],
                            block_size=p["block"])
    return pooled_hog_features(image, cell_size=p["cell"], bins=p["bins"],
                               pool_size=p["pool"])


EXTRACTORS = {"colour": extract_colour, "lbp": extract_lbp,
              "glcm": extract_glcm, "hog": extract_hog}


def _to_vector(out):
    return np.asarray(out, dtype=np.float32).ravel()


def verify_replicas(images):
    """Replicas must match src/features exactly at the current defaults."""
    print("Verifying parameterised replicas against src/features defaults...")
    for i, img in enumerate(images):
        checks = [
            ("colour (16 RGB bins, 16 hue bins)", colour_features(img),
             colour_block(img, 16, 16)),
            ("lbp (8 neighbours, radius 1, 2x2 grid)", lbp_features(img),
             lbp_block(img, 8, 1, (2, 2))),
            ("glcm (d=1, 4 angles)", glcm_features(img),
             glcm_block(img, (1,), (0, 45, 90, 135))),
        ]
        for name, ref, out in checks:
            if ref.shape != out.shape or not np.array_equal(ref, out):
                raise SystemExit(f"Replica differs from src/features on image {i}: {name}")
    print(f"  OK: identical on {len(images)} images\n")


# ==========================================================================
# Parallel helper (one persistent worker pool for the whole run)
# ==========================================================================
PARALLEL = None


def _apply_chunk(fn, chunk, args):
    return [fn(x, *args) for x in chunk]


def parallel_map(fn, items, desc, *args):
    """fn(item, *args) for every item, order preserved, bounded memory."""
    if PARALLEL is None:
        return [fn(x, *args) for x in tqdm(items, desc=desc, unit="img", leave=False)]
    chunks = [items[i:i + CHUNK_SIZE] for i in range(0, len(items), CHUNK_SIZE)]
    out = []
    with tqdm(total=len(items), desc=desc, unit="img", leave=False) as bar:
        for i in range(0, len(chunks), N_JOBS):
            group = chunks[i:i + N_JOBS]
            for res in PARALLEL(delayed(_apply_chunk)(fn, c, args) for c in group):
                out.extend(res)
            bar.update(sum(len(c) for c in group))
    return out


def _extract_vec(image, fn, params):
    return _to_vector(fn(image, params))


def measure_ms_per_image(fn, params, images):
    """Single-process timing on a sample: independent of N_JOBS."""
    sample = images[:TIME_SAMPLE]
    fn(sample[0], params)  # warm-up
    t0 = time.perf_counter()
    for img in sample:
        fn(img, params)
    return (time.perf_counter() - t0) / len(sample) * 1000


# ==========================================================================
# Search-space helpers
# ==========================================================================
def canonical(family, p):
    p = dict(p)
    if family == "hog" and p["pool"] is not None:
        p["block"] = None  # pooled HOG has no block normalisation to vary
    return p


def is_valid(family, p, side):
    if family == "hog":
        cells = side // p["cell"]
        return cells >= (p["block"] if p["pool"] is None else p["pool"])
    if family == "lbp":
        return side > 2 * p["pr"][1] + 8
    return True


def expand_space(family, side):
    keys = list(SPACE[family])
    seen, out = set(), []
    for values in itertools.product(*SPACE[family].values()):
        p = canonical(family, dict(zip(keys, values)))
        k = json.dumps(p, sort_keys=True)
        if k not in seen and is_valid(family, p, side):
            seen.add(k)
            out.append(p)
    return out


def label_of(params):
    return ", ".join(f"{k}={v}" for k, v in params.items())


def check_wiring(image):
    """Every searched parameter must actually change the extractor's output."""
    print("Checking that every searched parameter changes the output...")
    for family, space in SPACE.items():
        fn = EXTRACTORS[family]
        base = canonical(family, {k: v[0] for k, v in space.items()})
        ref = _to_vector(fn(image, base))
        for key, values in space.items():
            changed = False
            for v in values[1:]:
                out = _to_vector(fn(image, canonical(family, {**base, key: v})))
                if out.shape != ref.shape or not np.allclose(out, ref):
                    changed = True
                    break
            if len(values) > 1 and not changed:
                raise SystemExit(f"Parameter '{key}' of '{family}' has NO effect on the output.")
    print("  OK\n")


# ==========================================================================
# kNN via distance matrices
# ==========================================================================
def standardize(Xtr, Xva):
    sc = StandardScaler()
    return (sc.fit_transform(Xtr).astype(np.float32),
            sc.transform(Xva).astype(np.float32))


def sq_distances(Xva, Xtr):
    d = (Xva ** 2).sum(1)[:, None] - 2.0 * (Xva @ Xtr.T) + (Xtr ** 2).sum(1)[None, :]
    np.maximum(d, 0, out=d)
    return d.astype(np.float32)


def accuracy_from_distances(D, ytr_idx, classes, y_val, k):
    if k == 1:
        pred = ytr_idx[D.argmin(axis=1)]
    else:
        nn = np.argpartition(D, k - 1, axis=1)[:, :k]
        votes = np.apply_along_axis(np.bincount, 1, ytr_idx[nn],
                                    minlength=len(classes))
        pred = votes.argmax(axis=1)
    return float(np.mean(classes[pred] == y_val))


# ==========================================================================
# Pareto / selection
# ==========================================================================
def pareto_mask(acc, cost, dims):
    """True where no other point is >= accuracy, <= time, <= dims (one strict)."""
    keep = np.ones(len(acc), dtype=bool)
    for i in range(len(acc)):
        dominated = ((acc >= acc[i]) & (cost <= cost[i]) & (dims <= dims[i]) &
                     ((acc > acc[i]) | (cost < cost[i]) | (dims < dims[i])))
        if dominated.any():
            keep[i] = False
    return keep


def recommend(df, n_val):
    best = df["val_accuracy"].max()
    se = np.sqrt(best * (1 - best) / n_val)
    ok = df[df["val_accuracy"] >= best - TOLERANCE_SE * se]
    return ok.sort_values(["cost_ms", "feature_count"]).iloc[0]


def select_finalists(df, n_val):
    front = df[pareto_mask(df["val_accuracy"].values, df["cost_ms"].values,
                           df["feature_count"].values)].sort_values("cost_ms")
    keep = set(front.index)
    if TOP_PER_FAMILY and len(front) > TOP_PER_FAMILY:
        pick = np.unique(np.linspace(0, len(front) - 1, TOP_PER_FAMILY).round().astype(int))
        keep = set(front.index[pick])
    keep.add(df["val_accuracy"].idxmax())
    keep.add(recommend(df, n_val).name)
    return df.loc[sorted(keep)]


# ==========================================================================
# Stage 1: one family at a time
# ==========================================================================
def config_id(salt, family, params):
    raw = salt + family + json.dumps(params, sort_keys=True)
    return hashlib.md5(raw.encode()).hexdigest()[:10]


def cache_paths(cid):
    return (os.path.join(CACHE_DIR, f"{cid}_train.npy"),
            os.path.join(CACHE_DIR, f"{cid}_val.npy"))


def _timed_call(fn):
    return lambda image, params: _to_vector(fn(image, params))


def run_stage1(salt, train_imgs, val_imgs, ytr_idx, classes, y_val, k):
    csv_path = os.path.join(RESULTS_DIR, "stage1_family_results.csv")
    done = {}
    if os.path.exists(csv_path):
        for row in pd.read_csv(csv_path).to_dict("records"):
            done[row["id"]] = row
        print(f"Resumed {len(done)} stage-1 result(s) from {csv_path}")

    jobs = [(f, p) for f in FAMILIES for p in expand_space(f, IMG_SIDE)]
    rows, t_start = [], time.perf_counter()

    for n, (family, params) in enumerate(jobs, 1):
        cid = config_id(salt, family, params)
        ftr, fva = cache_paths(cid)
        if cid in done and os.path.exists(ftr) and os.path.exists(fva):
            rows.append(done[cid])
            continue

        print(f"\n[{n}/{len(jobs)}] (elapsed {(time.perf_counter() - t_start) / 60:.1f} min) "
              f"{family}: {label_of(params)}")
        fn = EXTRACTORS[family]

        t0 = time.perf_counter()
        Xtr = np.asarray(parallel_map(_extract_vec, train_imgs, f"  {family} train", fn, params),
                         dtype=np.float32)
        Xva = np.asarray(parallel_map(_extract_vec, val_imgs, f"  {family} val", fn, params),
                         dtype=np.float32)
        wall = time.perf_counter() - t0
        np.save(ftr, Xtr)
        np.save(fva, Xva)

        cost_ms = measure_ms_per_image(_timed_call(fn), params, train_imgs)
        Ztr, Zva = standardize(Xtr, Xva)
        acc = accuracy_from_distances(sq_distances(Zva, Ztr), ytr_idx, classes, y_val, k)

        row = {"id": cid, "family": family, "label": label_of(params),
               "params": json.dumps(params, sort_keys=True),
               "val_accuracy": acc, "feature_count": int(Xtr.shape[1]),
               "cost_ms": cost_ms, "extraction_wall_s": wall}
        rows.append(row)
        done[cid] = row  # keep earlier results in the CSV too, so a crash loses nothing
        pd.DataFrame(list(done.values())).to_csv(csv_path, index=False)
        print(f"  acc={acc:.4f} | dims={row['feature_count']} | {cost_ms:.2f} ms/img")

    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    return df


# ==========================================================================
# Stage 2: exact search over finalist combinations
# ==========================================================================
def run_stage2(stage1, preprocess_ms, ytr_idx, classes, y_val, k, n_val):
    finalists, dists = {}, {}
    for family in FAMILIES:
        fam_df = stage1[stage1["family"] == family]
        fin = select_finalists(fam_df, n_val)
        finalists[family] = fin
        print(f"  {family}: {len(fam_df)} candidates -> {len(fin)} finalists")
        for _, r in fin.iterrows():
            ftr, fva = cache_paths(r["id"])
            Ztr, Zva = standardize(np.load(ftr), np.load(fva))
            dists[r["id"]] = sq_distances(Zva, Ztr)

    options = {f: list(finalists[f].itertuples(index=False)) for f in FAMILIES}
    if ALLOW_DROP_FAMILY:
        options = {f: o + [None] for f, o in options.items()}

    combos = [c for c in itertools.product(*options.values()) if any(x is not None for x in c)]
    print(f"  evaluating {len(combos)} combinations...")

    buf = np.empty_like(next(iter(dists.values())))
    rows = []
    for combo in tqdm(combos, desc="  combinations", leave=False):
        chosen = {f: c for f, c in zip(FAMILIES, combo) if c is not None}
        ids = list(chosen.values())
        np.copyto(buf, dists[ids[0].id])
        for c in ids[1:]:
            buf += dists[c.id]
        acc = accuracy_from_distances(buf, ytr_idx, classes, y_val, k)
        rows.append({
            **{f"{f}_id": (chosen[f].id if f in chosen else None) for f in FAMILIES},
            "val_accuracy": acc,
            "feature_count": int(sum(c.feature_count for c in ids)),
            "cost_ms": float(preprocess_ms + sum(c.cost_ms for c in ids)),
            "params": json.dumps({f: json.loads(chosen[f].params) for f in chosen}),
            "summary": " | ".join(f"{f}[{chosen[f].label}]" for f in chosen),
        })
    return pd.DataFrame(rows)


# ==========================================================================
# Reporting
# ==========================================================================
def plot_results(df, front, best_i, rec_i, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed - skipping plot.")
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, col, xl in [(axes[0], "cost_ms", "ms per image (preprocessing + extraction)"),
                        (axes[1], "feature_count", "feature count")]:
        ax.scatter(df[col], df["val_accuracy"], s=10, alpha=0.3, label="all combinations")
        f = df[front].sort_values(col)
        ax.plot(f[col], f["val_accuracy"], "o-", ms=4, lw=1, label="Pareto front")
        ax.scatter(df.loc[best_i, col], df.loc[best_i, "val_accuracy"], marker="s", s=70,
                   facecolors="none", edgecolors="k", label="best accuracy")
        ax.scatter(df.loc[rec_i, col], df.loc[rec_i, "val_accuracy"], marker="*", s=160,
                   c="red", label="recommended")
        ax.set_xscale("log")
        ax.set_xlabel(xl)
        ax.set_ylabel("validation accuracy")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def pick_dict(row, cfg, k):
    return {"preprocessing": {**cfg, "resolution": list(cfg["resolution"])},
            "descriptors": json.loads(row["params"]),
            "knn_k": k,
            "val_accuracy": row["val_accuracy"],
            "feature_count": int(row["feature_count"]),
            "est_ms_per_image": row["cost_ms"]}


# ==========================================================================
# Main
# ==========================================================================
def run():
    global IMG_SIDE
    if not os.path.exists(PREPROC_CONFIG):
        raise SystemExit(f"Missing {PREPROC_CONFIG}. Run the preprocessing experiment first.")
    with open(PREPROC_CONFIG) as fh:
        cfg = json.load(fh)
    cfg["resolution"] = tuple(cfg["resolution"])
    IMG_SIDE = cfg["resolution"][0]
    k = int(cfg.get("knn_k", 1))
    if cfg.get("distance_metric", "euclidean") != "euclidean":
        raise SystemExit("This script supports the euclidean metric only.")
    print(f"Preprocessing: {cfg}\nN_JOBS={N_JOBS}\n")

    _, y_train, raw_train = load_split("train")
    _, y_val, raw_val = load_split("val")
    y_train, y_val = np.asarray(y_train), np.asarray(y_val)
    if MAX_IMAGES:
        n_val = max(1, MAX_IMAGES // 4)
        raw_train, y_train = raw_train[:MAX_IMAGES], y_train[:MAX_IMAGES]
        raw_val, y_val = raw_val[:n_val], y_val[:n_val]
        print(f"SMOKE TEST: {len(raw_train)} train / {len(raw_val)} val images")
    print(f"Train: {len(raw_train)} | Val: {len(raw_val)}")

    # Preprocess once; every descriptor then works on the same images
    t0 = time.perf_counter()
    train_imgs = parallel_map(apply_preprocessing, raw_train, "preprocess train", cfg)
    val_imgs = parallel_map(apply_preprocessing, raw_val, "preprocess val", cfg)
    print(f"Preprocessing done in {time.perf_counter() - t0:.0f}s")

    sample = raw_train[:TIME_SAMPLE]
    t0 = time.perf_counter()
    for img in sample:
        apply_preprocessing(img, cfg)
    preprocess_ms = (time.perf_counter() - t0) / len(sample) * 1000
    print(f"Preprocessing cost: {preprocess_ms:.1f} ms/image\n")

    verify_fast_filters(raw_train[:2])
    verify_replicas(train_imgs[:3])
    check_wiring(train_imgs[0])

    classes, ytr_idx = np.unique(y_train, return_inverse=True)
    salt = json.dumps(cfg, sort_keys=True) + f"|{MAX_IMAGES}|{len(train_imgs)}"

    print("===== STAGE 1: each family alone =====")
    stage1 = run_stage1(salt, train_imgs, val_imgs, ytr_idx, classes, y_val, k)

    print("\n===== STAGE 2: combinations of Pareto finalists =====")
    stage2 = run_stage2(stage1, preprocess_ms, ytr_idx, classes, y_val, k, len(val_imgs))
    front = pareto_mask(stage2["val_accuracy"].values, stage2["cost_ms"].values,
                        stage2["feature_count"].values)
    best_i = stage2["val_accuracy"].idxmax()
    rec = recommend(stage2, len(val_imgs))
    rec_i = rec.name

    stage2.to_csv(os.path.join(RESULTS_DIR, "stage2_combination_results.csv"), index=False)
    stage2[front].sort_values("cost_ms").to_csv(
        os.path.join(RESULTS_DIR, "pareto_front.csv"), index=False)
    plot_results(stage2, front, best_i, rec_i, os.path.join(RESULTS_DIR, "accuracy_vs_cost.png"))

    out = {"best_accuracy": pick_dict(stage2.loc[best_i], cfg, k),
           "recommended": pick_dict(rec, cfg, k),
           "selection_rule": f"cheapest within {TOLERANCE_SE} standard error(s) of best accuracy"}
    with open(os.path.join(RESULTS_DIR, "best_descriptor_config.json"), "w") as fh:
        json.dump(out, fh, indent=4)

    show = ["val_accuracy", "feature_count", "cost_ms"]
    print("\n===== RESULTS =====")
    for name, i in [("Best accuracy", best_i), ("Recommended", rec_i)]:
        r = stage2.loc[i]
        print(f"\n{name}: acc={r['val_accuracy']:.4f} | dims={int(r['feature_count'])} "
              f"| {r['cost_ms']:.1f} ms/img\n  {r['summary']}")
    print(f"\nPareto front: {int(front.sum())} configurations (pareto_front.csv)")
    print(stage2[front].sort_values("cost_ms")[show].head(15).to_string(index=False))
    print(f"\nSaved to {RESULTS_DIR}/")


def main():
    global PARALLEL
    if N_JOBS == 1:
        PARALLEL = None
        run()
    else:
        with Parallel(n_jobs=N_JOBS, prefer="threads") as pool:
            PARALLEL = pool
            run()


if __name__ == "__main__":
    main()