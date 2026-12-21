"""Row-normalised confusion matrix figure (37 breeds)."""

from matplotlib.figure import Figure
from sklearn.metrics import ConfusionMatrixDisplay


def save_confusion_matrix(y_true, y_pred, path, title):
    fig = Figure(figsize=(14, 12))
    ax = fig.subplots()
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, normalize="true", include_values=False,
        ax=ax, xticks_rotation=90, colorbar=True,
    )
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)