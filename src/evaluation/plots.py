"""Line plots for VAL accuracy versus K and versus mRMR k."""

from matplotlib.figure import Figure


def plot_knn_grid(grid, path):
    sets = list(dict.fromkeys(grid["feature_set"]))
    cols = 3
    rows = -(-len(sets) // cols)
    fig = Figure(figsize=(5 * cols, 3.5 * rows))
    axes = fig.subplots(rows, cols, squeeze=False).ravel()
    for ax, name in zip(axes, sets):
        sub = grid[grid["feature_set"] == name]
        for metric, g in sub.groupby("metric"):
            g = g.sort_values("k")
            ax.plot(g["k"], g["val_accuracy"], marker="o", label=metric)
        ax.set_title(name)
        ax.set_xlabel("K")
        ax.set_ylabel("VAL accuracy")
        ax.set_xticks(sorted(sub["k"].unique()))
        ax.legend()
    for ax in axes[len(sets):]:
        ax.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def plot_mrmr(mrmr_df, path):
    fig = Figure(figsize=(6, 4))
    ax = fig.subplots()
    ax.plot(mrmr_df["k"], mrmr_df["val_accuracy"], marker="o")
    ax.set_xlabel("mRMR k (selected features)")
    ax.set_ylabel("VAL accuracy (K-NN, ALL)")
    ax.set_xticks(mrmr_df["k"].tolist())
    ax.set_title("mRMR: VAL accuracy versus k")
    fig.tight_layout()
    fig.savefig(path, dpi=150)