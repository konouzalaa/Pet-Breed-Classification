"""Accuracy and macro-F1 via scikit-learn."""

from sklearn.metrics import accuracy_score, f1_score


def summarise(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "n": int(len(y_true)),
    }