"""mRMR feature selection with the `mrmr-selection` library (import name `mrmr`).

Fit on TRAIN only. The measures are passed explicitly so the report does not
depend on library defaults; library_info() records what the installed version
actually does.
"""

import importlib.metadata as importlib_metadata
import inspect
import time

import numpy as np
import pandas as pd
from mrmr import mrmr_classif

PACKAGE_NAME = "mrmr-selection"
# Verify these against the installed version (see library_info()).
RELEVANCE = "f"        # ANOVA F-statistic between feature and label
REDUNDANCY = "c"       # absolute Pearson correlation between two features
DENOMINATOR = "mean"   # average redundancy over the features already selected


def library_info():
    try:
        version = importlib_metadata.version(PACKAGE_NAME)
    except importlib_metadata.PackageNotFoundError:
        version = "not installed"
    return {
        "package": PACKAGE_NAME,
        "version": version,
        "relevance": RELEVANCE,
        "redundancy": REDUNDANCY,
        "denominator": DENOMINATOR,
        "signature": str(inspect.signature(mrmr_classif)),
        "docstring": (mrmr_classif.__doc__ or "").strip(),
    }


def non_constant_columns(X_train):
    """Indices of columns with non-zero variance on TRAIN."""
    return np.flatnonzero(np.asarray(X_train).std(axis=0) > 0)


def select_mrmr(X_train, y_train, k):
    """Greedy mRMR on TRAIN. Returns (column indices in selection order, seconds)."""
    X_train = np.asarray(X_train)
    n_features = X_train.shape[1]
    if not 1 <= k <= n_features:
        raise ValueError(f"k={k} must be between 1 and {n_features}")
    df = pd.DataFrame(X_train, columns=[str(i) for i in range(n_features)])
    start = time.perf_counter()
    selected = mrmr_classif(
        X=df,
        y=pd.Series(np.asarray(y_train)),
        K=k,
        relevance=RELEVANCE,
        redundancy=REDUNDANCY,
        denominator=DENOMINATOR,
        show_progress=False,
    )
    seconds = time.perf_counter() - start
    indices = [int(c) for c in selected]
    if len(indices) != k or len(set(indices)) != k:
        raise RuntimeError(f"mRMR returned {len(indices)} features, expected {k} unique")
    return indices, seconds