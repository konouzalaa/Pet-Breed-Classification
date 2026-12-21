""" feature sets, mRMR on ALL, 1-NN / K-NN grid on VAL, one TEST evaluation.

Run from the repository root:
    python -m src.experiments.full_pipeline_experiment

Inputs in data/features/ (written by the extraction steps):
    handcrafted_{colour,lbp,glcm,hog,pooled_hog,all}_{split}.npy   (hog is optional)
    vit_{split}.npy, bovw_{100,200,500}_{split}.npy
    handcrafted_{split}_labels.npy, vit_{split}_labels.npy, bovw_{K}_{split}_labels.npy
    Optional: extraction_times.json  {feature_set_or_bovw_K: seconds_per_image}
    Optional: all_{K}_feature_dictionary.json  (names; list of {index, name, ...})

Outputs in results/milestone1/. TEST is evaluated once per feature set with the
setting chosen on VAL; no decision uses TEST.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.classification.feature_selection import library_info, non_constant_columns, select_mrmr
from src.classification.knn import predict_all
from src.evaluation.confusion_matrix import save_confusion_matrix
from src.evaluation.metrics import summarise
from src.evaluation.plots import plot_knn_grid, plot_mrmr
from src.evaluation.timing import current_rss_mb, hardware_info, timed_call

FEATURE_DIR = Path("data/features")
OUT_DIR = Path("results/milestone1")
SPLITS = ("train", "val", "test")
BOVW_SIZES = (100, 200, 500)
MRMR_KS = (20, 50, 100)
KNN_KS = (3, 5, 9, 15)
KNN_METRICS = ("euclidean", "cosine")
HANDCRAFTED_FILES = {
    "colour": "handcrafted_colour",
    "lbp": "handcrafted_lbp",
    "glcm": "handcrafted_glcm",
    "hog": "handcrafted_hog",
    "pooled_hog": "handcrafted_pooled_hog",
    "handcrafted_all": "handcrafted_all",
    "backbone": "vit",
}
METHODS = ("handcrafted", "backbone", "bovw")


def block_file(name, split):
    if name.startswith("bovw_"):
        return FEATURE_DIR / f"{name}_{split}.npy"
    return FEATURE_DIR / f"{HANDCRAFTED_FILES[name]}_{split}.npy"


def load_labels(split):
    y = np.load(FEATURE_DIR / f"handcrafted_{split}_labels.npy", allow_pickle=True)
    paths = [FEATURE_DIR / f"vit_{split}_labels.npy"]
    paths += [FEATURE_DIR / f"bovw_{K}_{split}_labels.npy" for K in BOVW_SIZES]
    for path in paths:
        if not np.array_equal(y, np.load(path, allow_pickle=True)):
            raise ValueError(f"label mismatch between handcrafted and {path}")
    return y


def load_json_if_exists(path):
    if not path.exists():
        return {}
    with open(path) as fh:
        return json.load(fh)


def load_feature_names(K, n):
    path = FEATURE_DIR / f"all_{K}_feature_dictionary.json"
    if not path.exists():
        return [f"feature_{i}" for i in range(n)]
    with open(path) as fh:
        data = json.load(fh)
    entries = data.get("features", data) if isinstance(data, dict) else data
    if not isinstance(entries, list):
        raise ValueError(f"unexpected dictionary layout in {path}")
    by_index = {int(e["index"]): e["name"] for e in entries}
    return [by_index.get(i, f"feature_{i}") for i in range(n)]


def standardise(train, *others):
    """Scale every feature with TRAIN mean and std."""
    mean = train.mean(axis=0)
    std = train.std(axis=0)
    std = np.where(std > 0, std, 1.0)
    return [(a - mean) / std for a in (train, *others)]


def knn_grid(Ztr, ytr, Zva, yva, name):
    rows = []
    for metric in KNN_METRICS:
        for k in KNN_KS:
            pred, seconds = timed_call(predict_all, Ztr, ytr, Zva, k, metric)
            s = summarise(yva, pred)
            rows.append({
                "feature_set": name, "k": k, "metric": metric,
                "val_accuracy": s["accuracy"], "val_macro_f1": s["macro_f1"],
                "val_seconds_per_image": seconds / len(Zva),
            })
    return pd.DataFrame(rows)


def evaluate_feature_set(name, X, y):
    Ztr, Zva, Zte = standardise(X["train"], X["val"], X["test"])
    ytr, yva, yte = y["train"], y["val"], y["test"]

    nn_val = summarise(yva, predict_all(Ztr, ytr, Zva, 1, "euclidean"))
    grid = knn_grid(Ztr, ytr, Zva, yva, name)
    best = grid.loc[grid["val_accuracy"].idxmax()]  # first maximum in grid order on ties
    k_best, metric_best = int(best["k"]), str(best["metric"])

    nn_test = summarise(yte, predict_all(Ztr, ytr, Zte, 1, "euclidean"))
    knn_pred, test_seconds = timed_call(predict_all, Ztr, ytr, Zte, k_best, metric_best)
    knn_test = summarise(yte, knn_pred)

    summary = {
        "feature_set": name,
        "n_features": int(X["train"].shape[1]),
        "val_1nn_accuracy": nn_val["accuracy"], "val_1nn_macro_f1": nn_val["macro_f1"],
        "val_knn_accuracy": float(best["val_accuracy"]), "val_knn_macro_f1": float(best["val_macro_f1"]),
        "knn_k": k_best, "knn_metric": metric_best,
        "test_1nn_accuracy": nn_test["accuracy"], "test_1nn_macro_f1": nn_test["macro_f1"],
        "test_knn_accuracy": knn_test["accuracy"], "test_knn_macro_f1": knn_test["macro_f1"],
        "test_knn_seconds_per_image": test_seconds / len(Zte),
        "rss_mb_after_stage": current_rss_mb(),
    }
    return {"summary": summary, "grid": grid, "test_pred": knn_pred, "chosen": (k_best, metric_best)}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "figures").mkdir(exist_ok=True)
    (OUT_DIR / "selected_features").mkdir(exist_ok=True)

    y = {s: load_labels(s) for s in SPLITS}
    sizes = {s: int(len(y[s])) for s in SPLITS}

    required = ["handcrafted_all", "backbone"] + [f"bovw_{K}" for K in BOVW_SIZES]
    optional = [n for n in HANDCRAFTED_FILES if n not in required]
    missing = [n for n in optional if not all(block_file(n, s).exists() for s in SPLITS)]
    for n in required:
        for s in SPLITS:
            if not block_file(n, s).exists():
                raise FileNotFoundError(f"required feature file missing: {block_file(n, s)}")
    available = [n for n in HANDCRAFTED_FILES if n not in missing] + [f"bovw_{K}" for K in BOVW_SIZES]

    blocks = {s: {n: np.load(block_file(n, s)) for n in available} for s in SPLITS}
    for n in available:
        for s in SPLITS:
            if blocks[s][n].shape[0] != sizes[s]:
                raise ValueError(f"{n} {s}: {blocks[s][n].shape[0]} rows, labels have {sizes[s]}")

    # 1) Single feature sets (including BoVW at each K): 1-NN and K-NN grid on VAL, one TEST evaluation.
    results = {}
    for n in available:
        results[n] = evaluate_feature_set(n, {s: blocks[s][n] for s in SPLITS}, y)
        print(f"done {n}: {results[n]['summary']}")

    # 2) BoVW vocabulary size: chosen on VAL with 1-NN accuracy.
    bovw_names = [f"bovw_{K}" for K in BOVW_SIZES]
    best_bovw = max(bovw_names, key=lambda n: results[n]["summary"]["val_1nn_accuracy"])
    K_STAR = int(best_bovw.split("_")[1])

    # 3) ALL = handcrafted_all + backbone + BoVW(K*), concatenated in that order.
    X_all = {s: np.hstack([blocks[s]["handcrafted_all"], blocks[s]["backbone"], blocks[s][best_bovw]])
             for s in SPLITS}
    results["all"] = evaluate_feature_set("all", X_all, y)
    k_all, metric_all = results["all"]["chosen"]
    dims = {"handcrafted": blocks["train"]["handcrafted_all"].shape[1],
            "backbone": blocks["train"]["backbone"].shape[1],
            "bovw": blocks["train"][best_bovw].shape[1]}
    method_of = np.array(sum([[m] * dims[m] for m in METHODS], []))

    # 4) mRMR on ALL, fitted on TRAIN only. Each k is a separate run so selection time is per k.
    keep = non_constant_columns(X_all["train"])
    names = load_feature_names(K_STAR, X_all["train"].shape[1])
    mrmr_rows = []
    for k in MRMR_KS:
        local, seconds = select_mrmr(X_all["train"][:, keep], y["train"], k)
        idx = keep[np.asarray(local)]
        Ztr, Zva, Zte = standardise(*[X_all[s][:, idx] for s in SPLITS])
        pv, sv = timed_call(predict_all, Ztr, y["train"], Zva, k_all, metric_all)
        pt = predict_all(Ztr, y["train"], Zte, k_all, metric_all)
        sv_s, st_s = summarise(y["val"], pv), summarise(y["test"], pt)
        counts = {m: int(np.sum(method_of[idx] == m)) for m in METHODS}
        mrmr_rows.append({
            "k": k, "selection_seconds": seconds,
            "val_accuracy": sv_s["accuracy"], "val_macro_f1": sv_s["macro_f1"],
            "test_accuracy": st_s["accuracy"], "test_macro_f1": st_s["macro_f1"],
            "knn_k": k_all, "knn_metric": metric_all,
            "val_seconds_per_image": sv / len(Zva),
            **{f"selected_{m}": counts[m] for m in METHODS},
        })
        with open(OUT_DIR / "selected_features" / f"mrmr_k{k}.json", "w") as fh:
            json.dump([{"index": int(i), "name": names[i], "method": str(method_of[i])}
                       for i in idx], fh, indent=2)
    mrmr_df = pd.DataFrame(mrmr_rows)
    k_star_mrmr = int(mrmr_df.loc[mrmr_df["val_accuracy"].idxmax(), "k"])

    # 5) Tables and figures.
    summaries = pd.DataFrame([results[n]["summary"] for n in available + ["all"]])
    summaries.to_csv(OUT_DIR / "table_1_2_feature_sets.csv", index=False)

    grid = pd.concat([results[n]["grid"] for n in available + ["all"]], ignore_index=True)
    chosen = {r["feature_set"]: (r["knn_k"], r["knn_metric"]) for _, r in summaries.iterrows()}
    grid["chosen"] = [chosen[f] == (k, m) for f, k, m in zip(grid["feature_set"], grid["k"], grid["metric"])]
    grid.to_csv(OUT_DIR / "table_1_3_knn_grid.csv", index=False)
    summaries[["feature_set", "knn_k", "knn_metric", "val_knn_accuracy",
               "test_knn_accuracy", "test_knn_macro_f1"]].to_csv(
        OUT_DIR / "table_1_3_chosen_settings.csv", index=False)

    mrmr_df.to_csv(OUT_DIR / "table_1_4_mrmr.csv", index=False)

    cost = []
    times = load_json_if_exists(FEATURE_DIR / "extraction_times.json")
    for n in available + ["all"]:
        cost.append({"item": f"extraction:{n}", "seconds_per_image": times.get(n),
                     "knn_seconds_per_image_test": results[n]["summary"]["test_knn_seconds_per_image"],
                     "rss_mb": results[n]["summary"]["rss_mb_after_stage"]})
    for r in mrmr_rows:
        cost.append({"item": f"mrmr:k={r['k']}", "seconds_per_image": None,
                     "knn_seconds_per_image_test": None, "rss_mb": None,
                     "selection_seconds": r["selection_seconds"]})
    pd.DataFrame(cost).to_csv(OUT_DIR / "table_1_5_cost.csv", index=False)

    plot_knn_grid(grid[grid["feature_set"].isin(available + ["all"])], OUT_DIR / "figures" / "val_accuracy_vs_K.png")
    plot_mrmr(mrmr_df, OUT_DIR / "figures" / "mrmr_val_accuracy_vs_k.png")
    for n in available + ["all"]:
        save_confusion_matrix(y["test"], results[n]["test_pred"],
                              OUT_DIR / "figures" / f"confusion_test_{n}.png",
                              f"TEST confusion (row-normalised): {n}, K-NN k={results[n]['chosen'][0]} {results[n]['chosen'][1]}")

    info = library_info()
    with open(OUT_DIR / "mrmr_library_info.txt", "w") as fh:
        fh.write(f"{info['package']} {info['version']}\n")
        fh.write(f"relevance={info['relevance']} redundancy={info['redundancy']} denominator={info['denominator']}\n")
        fh.write(f"signature: {info['signature']}\n\n{info['docstring']}\n")
    meta = {
        "split_sizes": sizes,
        "missing_feature_sets": missing,
        "feature_dims": dims,
        "bovw_k_chosen_on_val_1nn": K_STAR,
        "all_knn_setting": {"k": int(k_all), "metric": metric_all},
        "mrmr_k_chosen_on_val": k_star_mrmr,
        "mrmr_library": {k: v for k, v in info.items() if k != "docstring"},
        "hardware": hardware_info(),
        "seeds": "none used: kNN and mRMR are deterministic on fixed splits",
    }
    with open(OUT_DIR / "run_metadata.json", "w") as fh:
        json.dump(meta, fh, indent=2, default=str)
    print(f"Milestone 1 outputs written to {OUT_DIR}; K*={K_STAR}, mRMR k*={k_star_mrmr}")


if __name__ == "__main__":
    main()