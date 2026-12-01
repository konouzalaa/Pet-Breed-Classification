import numpy as np

EPS = 1e-12  # small epsilon to avoid division by zero in cosine distance


def calculate_euclidean_distances(x_train, x_test):
    differences = x_train - x_test
    return np.sqrt(np.sum(differences ** 2, axis=1))


def calculate_cosine_distances(x_train, x_test):
    # distance = 1 - cosine similarity; epsilon guards zero-norm vectors
    dots = x_train @ x_test
    norms = np.linalg.norm(x_train, axis=1) * np.linalg.norm(x_test)
    return 1.0 - dots / (norms + EPS)


def calculate_distances(x_train, x_test, metric="euclidean"):
    if metric == "euclidean":
        return calculate_euclidean_distances(x_train, x_test)
    if metric == "cosine":
        return calculate_cosine_distances(x_train, x_test)
    raise ValueError("metric must be 'euclidean' or 'cosine'")


def predict_one(X_train, y_train, x_test, k, metric):  # k=1 for 1-nn
    distances = calculate_distances(X_train, x_test, metric)

    # k nearest neighbours, ordered nearest -> farthest.
    # Stable sort: exact distance ties are resolved by lower index.
    nearest_idx = np.argsort(distances, kind="stable")[:k]
    nearest_labels = y_train[nearest_idx]

    # Majority vote (uniform weights)
    classes, counts = np.unique(nearest_labels, return_counts=True)
    tied_classes = classes[counts == counts.max()]

    # Tie-break: the nearest neighbour among the tied classes.
    # nearest_labels is already ordered by distance, so the first match wins.
    for label in nearest_labels:
        if label in tied_classes:
            return label


def predict_all(X_train, y_train, X_test, k, metric):
    if not 1 <= k <= len(X_train):
        raise ValueError("k must be between 1 and the number of training samples")
    predictions = np.empty(len(X_test), dtype=y_train.dtype)
    for i in range(len(X_test)):
        predictions[i] = predict_one(X_train, y_train, X_test[i], k, metric)
    return predictions