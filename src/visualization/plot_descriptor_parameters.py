
import os
import json
import itertools
import ast

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib import cm
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


# ==========================================================
# Configuration
# ==========================================================

RESULTS_DIR = "results/descriptors"
PLOT_DIR = os.path.join(RESULTS_DIR, "plots")

STAGE1_CSV = os.path.join(RESULTS_DIR, "stage1_family_results.csv")
STAGE2_CSV = os.path.join(RESULTS_DIR, "stage2_combination_results.csv")
PARETO_CSV = os.path.join(RESULTS_DIR, "pareto_front.csv")

os.makedirs(PLOT_DIR, exist_ok=True)

TOP_N = 15
MAX_SURFACES = 8

# ==========================================================
# Visual theme
# ==========================================================

BG = "#10142D"
HEADER = "#0A0E24"
CARD = "#1C2345"
CARD_LIGHT = "#252D55"

PURPLE = "#9565FF"
PINK = "#FF5CA8"
TEAL = "#35D6C3"
GOLD = "#FFC857"

TEXT = "#F4F2FF"
MUTED = "#A9B1D1"
BORDER = "#39436F"

FAMILY_COLORS = {
    "colour": PURPLE,
    "lbp": PINK,
    "glcm": TEAL,
    "hog": GOLD
}

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": CARD,
    "axes.edgecolor": BORDER,
    "axes.labelcolor": TEXT,
    "axes.titlecolor": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": TEXT,
    "grid.color": BORDER,
    "grid.alpha": 0.4,
    "legend.facecolor": CARD,
    "legend.edgecolor": BORDER,
    "savefig.facecolor": BG
})


# ==========================================================
# Load data
# ==========================================================

stage1 = pd.read_csv(STAGE1_CSV)
stage2 = pd.read_csv(STAGE2_CSV)

pareto = (
    pd.read_csv(PARETO_CSV)
    if os.path.exists(PARETO_CSV)
    else None
)

# Decode parameter dictionaries stored as JSON.
stage1["params_dict"] = stage1["params"].apply(json.loads)


def decode_value(value):
    """Convert JSON lists into hashable tuples for grouping."""
    if isinstance(value, list):
        return tuple(decode_value(v) for v in value)
    if isinstance(value, dict):
        return tuple(sorted(
            (k, decode_value(v)) for k, v in value.items()
        ))
    return value


families = ["colour", "lbp", "glcm", "hog"]


# ==========================================================
# Shared plotting helpers
# ==========================================================

def setup_figure(fig, title):
    fig.patch.set_facecolor(BG)

    fig.suptitle(
        title,
        fontsize=16,
        fontweight="bold",
        color=TEXT,
        y=0.98
    )


def style_axis(ax, title, xlabel, ylabel):
    ax.set_facecolor(CARD)

    ax.set_title(title, fontsize=12, color=TEXT, pad=12)
    ax.set_xlabel(xlabel, color=TEAL, labelpad=8)
    ax.set_ylabel(ylabel, color=PINK, labelpad=8)

    ax.tick_params(colors=MUTED)
    ax.grid(True, alpha=0.3)


def style_3d_axis(ax, title, xlabel="", ylabel=""):
    ax.set_facecolor(CARD)

    ax.set_title(title, color=TEXT, pad=16, fontsize=12)

    ax.set_xlabel(xlabel, color=TEAL, labelpad=10)
    ax.set_ylabel(ylabel, color=PINK, labelpad=10)
    ax.set_zlabel(
        "Validation Accuracy",
        color=GOLD,
        labelpad=10
    )

    ax.tick_params(colors=MUTED)

    ax.xaxis.pane.set_facecolor(CARD_LIGHT)
    ax.yaxis.pane.set_facecolor(CARD_LIGHT)
    ax.zaxis.pane.set_facecolor(HEADER)

    ax.xaxis.pane.set_edgecolor(BORDER)
    ax.yaxis.pane.set_edgecolor(BORDER)
    ax.zaxis.pane.set_edgecolor(BORDER)

    ax.grid(True, color=BORDER, alpha=0.4)


def save_plot(fig, filename):
    fig.savefig(
        os.path.join(PLOT_DIR, filename),
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)


def parameter_label(value):
    if isinstance(value, tuple):
        return str(value)
    if value is None:
        return "None"
    return str(value)


def add_value_labels(ax, values, axis="x"):
    labels = [parameter_label(v) for v in values]

    if axis == "x":
        ax.set_xticks(range(len(values)))
        ax.set_xticklabels(labels, rotation=35, ha="right")
    else:
        ax.set_yticks(range(len(values)))
        ax.set_yticklabels(labels)


# ==========================================================
# 1. Overall results
# ==========================================================

# ----------------------------------------------------------
# 1A. Top configurations per family
# ----------------------------------------------------------

for family in families:

    subset = (
        stage1[stage1["family"] == family]
        .nlargest(TOP_N, "val_accuracy")
        .sort_values("val_accuracy")
        .copy()
    )

    subset["configuration"] = subset["label"]

    fig, ax = plt.subplots(figsize=(12, 7))

    ax.barh(
        subset["configuration"],
        subset["val_accuracy"],
        color=FAMILY_COLORS[family],
        alpha=0.85
    )

    ax.set_xlabel("Validation Accuracy")
    ax.set_ylabel("Descriptor Configuration")

    ax.set_title(
        f"Top {TOP_N} {family.upper()} Configurations",
        fontsize=13
    )

    ax.grid(axis="x", alpha=0.3)

    save_plot(fig, f"{family}_top_configurations.png")


# ----------------------------------------------------------
# 1B. Best accuracy per descriptor family
# ----------------------------------------------------------

best_per_family = (
    stage1.loc[
        stage1.groupby("family")["val_accuracy"].idxmax()
    ]
    .sort_values("val_accuracy", ascending=False)
)

fig, ax = plt.subplots(figsize=(9, 5))

bars = ax.bar(
    best_per_family["family"],
    best_per_family["val_accuracy"],
    color=[
        FAMILY_COLORS[f]
        for f in best_per_family["family"]
    ],
    alpha=0.85
)

for bar, value in zip(bars, best_per_family["val_accuracy"]):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value,
        f"{value:.4f}",
        ha="center",
        va="bottom",
        fontsize=9,
        color=TEXT
    )

style_axis(
    ax,
    "Best Individual Descriptor Performance",
    "Descriptor Family",
    "Validation Accuracy"
)

save_plot(fig, "best_per_family.png")


# ----------------------------------------------------------
# 1C. Accuracy vs extraction cost
# ----------------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 7))

for family in families:

    subset = stage1[stage1["family"] == family]

    ax.scatter(
        subset["cost_ms"],
        subset["val_accuracy"],
        color=FAMILY_COLORS[family],
        label=family.upper(),
        alpha=0.7,
        s=35
    )

ax.set_xscale("log")

style_axis(
    ax,
    "Descriptor Accuracy vs Extraction Cost",
    "Extraction Time (ms/image)",
    "Validation Accuracy"
)

ax.legend()

save_plot(fig, "family_accuracy_vs_cost.png")


# ----------------------------------------------------------
# 1D. Accuracy vs feature count
# ----------------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 7))

for family in families:

    subset = stage1[stage1["family"] == family]

    ax.scatter(
        subset["feature_count"],
        subset["val_accuracy"],
        color=FAMILY_COLORS[family],
        label=family.upper(),
        alpha=0.7,
        s=35
    )

style_axis(
    ax,
    "Descriptor Accuracy vs Feature Count",
    "Number of Features",
    "Validation Accuracy"
)

ax.legend()

save_plot(fig, "family_accuracy_vs_features.png")


# ==========================================================
# 2. Combined descriptor configurations
# ==========================================================

# ----------------------------------------------------------
# 2A. Top combined configurations
# ----------------------------------------------------------

top = (
    stage2.nlargest(TOP_N, "val_accuracy")
    .sort_values("val_accuracy")
    .copy()
)

fig, ax = plt.subplots(figsize=(14, 8))

ax.barh(
    range(len(top)),
    top["val_accuracy"],
    color=PURPLE,
    alpha=0.85
)

ax.set_yticks(range(len(top)))
ax.set_yticklabels(
    [
        f"{i + 1}. {s[:100]}"
        for i, s in enumerate(top["summary"])
    ],
    fontsize=8
)

style_axis(
    ax,
    f"Top {TOP_N} Combined Descriptor Configurations",
    "Validation Accuracy",
    "Configuration"
)

save_plot(fig, "combined_top_configurations.png")


# ----------------------------------------------------------
# 2B. Combined accuracy vs cost
# ----------------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 7))

scatter = ax.scatter(
    stage2["cost_ms"],
    stage2["val_accuracy"],
    c=stage2["feature_count"],
    cmap="plasma",
    s=35,
    alpha=0.65
)

if pareto is not None and not pareto.empty:

    front = pareto.sort_values("cost_ms")

    ax.plot(
        front["cost_ms"],
        front["val_accuracy"],
        color=TEAL,
        marker="o",
        markersize=5,
        linewidth=1.5,
        label="Pareto Front"
    )

best = stage2.loc[stage2["val_accuracy"].idxmax()]

ax.scatter(
    best["cost_ms"],
    best["val_accuracy"],
    marker="*",
    s=250,
    color=GOLD,
    edgecolor=TEXT,
    label="Best Accuracy",
    zorder=5
)

ax.set_xscale("log")

cbar = fig.colorbar(scatter, ax=ax)
cbar.set_label("Feature Count", color=TEXT)
cbar.ax.tick_params(colors=MUTED)

style_axis(
    ax,
    "Combined Descriptor Accuracy vs Cost",
    "Total Cost (ms/image)",
    "Validation Accuracy"
)

ax.legend()

save_plot(fig, "combined_accuracy_vs_cost.png")


# ----------------------------------------------------------
# 2C. Combined accuracy vs feature count
# ----------------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 7))

scatter = ax.scatter(
    stage2["feature_count"],
    stage2["val_accuracy"],
    c=stage2["cost_ms"],
    cmap="plasma",
    s=40,
    alpha=0.7
)

cbar = fig.colorbar(scatter, ax=ax)
cbar.set_label("Total Cost (ms/image)", color=TEXT)
cbar.ax.tick_params(colors=MUTED)

ax.scatter(
    best["feature_count"],
    best["val_accuracy"],
    marker="*",
    s=250,
    color=GOLD,
    edgecolor=TEXT,
    label="Best Accuracy"
)

style_axis(
    ax,
    "Combined Descriptor Accuracy vs Feature Count",
    "Total Number of Features",
    "Validation Accuracy"
)

ax.legend()

save_plot(fig, "combined_accuracy_vs_features.png")


# ----------------------------------------------------------
# 2D. Three-dimensional accuracy / cost / dimensions
# ----------------------------------------------------------

fig = plt.figure(figsize=(12, 9))
ax = fig.add_subplot(111, projection="3d")

scatter = ax.scatter(
    stage2["cost_ms"],
    stage2["feature_count"],
    stage2["val_accuracy"],
    c=stage2["val_accuracy"],
    cmap="viridis",
    s=35,
    alpha=0.7
)

ax.scatter(
    best["cost_ms"],
    best["feature_count"],
    best["val_accuracy"],
    color=GOLD,
    marker="*",
    s=250,
    edgecolor=TEXT,
    label="Best Accuracy"
)

style_3d_axis(
    ax,
    "Combined Descriptor Performance",
    "Cost (ms/image)",
    "Feature Count"
)

ax.set_zlabel("Validation Accuracy", color=GOLD, labelpad=10)
ax.set_xscale("log")

fig.colorbar(scatter, ax=ax, shrink=0.6, pad=0.1,
             label="Validation Accuracy")

ax.legend()

ax.view_init(elev=28, azim=-135)

save_plot(fig, "combined_performance_3d.png")


# ----------------------------------------------------------
# 2E. Pareto front
# ----------------------------------------------------------

if pareto is not None and not pareto.empty:

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    axes[0].scatter(
        stage2["cost_ms"],
        stage2["val_accuracy"],
        color=PURPLE,
        alpha=0.25,
        s=20
    )

    axes[0].plot(
        pareto.sort_values("cost_ms")["cost_ms"],
        pareto.sort_values("cost_ms")["val_accuracy"],
        color=TEAL,
        marker="o",
        linewidth=2,
        label="Pareto Front"
    )

    axes[0].set_xscale("log")

    style_axis(
        axes[0],
        "Accuracy vs Cost Pareto Front",
        "Cost (ms/image)",
        "Validation Accuracy"
    )

    axes[0].legend()

    axes[1].scatter(
        stage2["feature_count"],
        stage2["val_accuracy"],
        color=PURPLE,
        alpha=0.25,
        s=20
    )

    axes[1].plot(
        pareto.sort_values("feature_count")["feature_count"],
        pareto.sort_values("feature_count")["val_accuracy"],
        color=GOLD,
        marker="o",
        linewidth=2,
        label="Pareto Configurations"
    )

    style_axis(
        axes[1],
        "Accuracy vs Feature Count",
        "Feature Count",
        "Validation Accuracy"
    )

    axes[1].legend()

    fig.tight_layout()

    save_plot(fig, "pareto_analysis.png")


# ==========================================================
# 3. Parameter analysis
# ==========================================================

# Decode all searched parameters into separate dataframe columns.

for family in families:

    mask = stage1["family"] == family

    for parameter in stage1.loc[mask, "params_dict"].iloc[0]:

        stage1.loc[mask, f"p_{parameter}"] = (
            stage1.loc[mask, "params_dict"]
            .apply(lambda p: parameter_label(p[parameter]))
        )


PARAMETERS = {
    "colour": ["rgb_bins", "hue_bins"],
    "lbp": ["pr", "grid"],
    "glcm": ["distances", "angles"],
    "hog": ["cell", "bins", "block", "pool"]
}


# ----------------------------------------------------------
# 3A. Individual parameter impact
# ----------------------------------------------------------

for family in families:

    subset = stage1[stage1["family"] == family]

    for parameter in PARAMETERS[family]:

        column = f"p_{parameter}"

        grouped = (
            subset.groupby(column, observed=True)
            ["val_accuracy"]
            .agg(["mean", "std", "count"])
            .reset_index()
        )

        grouped["std"] = grouped["std"].fillna(0)

        fig, ax = plt.subplots(figsize=(10, 6))

        x = np.arange(len(grouped))

        ax.bar(
            x,
            grouped["mean"],
            yerr=grouped["std"],
            capsize=4,
            color=FAMILY_COLORS[family],
            alpha=0.8
        )

        ax.set_xticks(x)
        ax.set_xticklabels(
            grouped[column],
            rotation=35,
            ha="right"
        )

        style_axis(
            ax,
            f"{family.upper()}: Impact of {parameter}",
            parameter,
            "Mean Validation Accuracy"
        )

        save_plot(
            fig,
            f"{family}_{parameter}_impact.png"
        )


# ==========================================================
# 4. Three-dimensional parameter surfaces
# ==========================================================

def get_parameter_values(subset, parameter):

    values = subset[f"p_{parameter}"].dropna().unique().tolist()

    # Keep numerical values numerically ordered where possible.
    try:
        values.sort(key=float)
    except (ValueError, TypeError):
        values.sort(key=str)

    return values


def encode_parameter(values):
    """
    Map discrete parameter values to numerical coordinates.
    The original parameter values remain as axis tick labels.
    """
    mapping = {
        value: i for i, value in enumerate(values)
    }

    return mapping


def plot_parameter_surfaces(family, param_x, param_y):

    subset = stage1[
        stage1["family"] == family
    ].copy()

    x_col = f"p_{param_x}"
    y_col = f"p_{param_y}"

    other_parameters = [
        p for p in PARAMETERS[family]
        if p not in [param_x, param_y]
    ]

    x_values = get_parameter_values(subset, param_x)
    y_values = get_parameter_values(subset, param_y)

    x_map = encode_parameter(x_values)
    y_map = encode_parameter(y_values)

    subset["_x"] = subset[x_col].map(x_map)
    subset["_y"] = subset[y_col].map(y_map)

    # Identify surfaces using the remaining fixed parameters.
    if other_parameters:

        group_cols = [
            f"p_{p}" for p in other_parameters
        ]

        groups = list(
            subset.groupby(group_cols, dropna=False, sort=False)
        )

        # Display the groups with the highest mean accuracy.
        groups.sort(
            key=lambda item: item[1]["val_accuracy"].mean(),
            reverse=True
        )

        groups = groups[:MAX_SURFACES]

    else:
        groups = [("All configurations", subset)]

    fig = plt.figure(figsize=(15, 10))
    ax = fig.add_subplot(111, projection="3d")

    surface_colors = [
        PURPLE, PINK, TEAL, GOLD,
        "#5B9BD5", "#A8DADC", "#E5989B", "#B8A1E3"
    ]

    legend_handles = []

    # Full coordinate grid.
    X, Y = np.meshgrid(
        np.arange(len(x_values)),
        np.arange(len(y_values))
    )

    for i, (group_name, group) in enumerate(groups):

        color = surface_colors[i % len(surface_colors)]

        # Average duplicate measurements, if any.
        matrix = group.pivot_table(
            index="_y",
            columns="_x",
            values="val_accuracy",
            aggfunc="mean"
        ).reindex(
            index=range(len(y_values)),
            columns=range(len(x_values))
        )

        Z = matrix.to_numpy(dtype=float)

        # Plot a surface only when enough measurements exist.
        if (
            len(x_values) >= 2
            and len(y_values) >= 2
            and np.isfinite(Z).all()
        ):

            ax.plot_surface(
                X,
                Y,
                Z,
                color=color,
                alpha=0.65,
                edgecolor=TEXT,
                linewidth=0.45,
                antialiased=True
            )

        else:

            # Incomplete parameter grids: plot available measurements.
            ax.scatter(
                group["_x"],
                group["_y"],
                group["val_accuracy"],
                color=color,
                s=45,
                alpha=0.85,
                depthshade=False
            )

        # Show the original experimental measurements.
        ax.scatter(
            group["_x"],
            group["_y"],
            group["val_accuracy"],
            color=TEXT,
            edgecolor=HEADER,
            linewidth=0.5,
            s=22,
            depthshade=False
        )

        # Construct legend label.
        if other_parameters:

            if len(other_parameters) == 1:
                label = (
                    f"{other_parameters[0]}={group_name}"
                )
            else:
                label = ", ".join(
                    f"{p}={v}"
                    for p, v in zip(other_parameters, group_name)
                )

        else:
            label = "All configurations"

        legend_handles.append(
            Patch(
                facecolor=color,
                alpha=0.7,
                label=label
            )
        )

    style_3d_axis(
        ax,
        f"{family.upper()}: {param_x} vs {param_y}",
    )

    ax.set_xticks(range(len(x_values)))
    ax.set_xticklabels(
        [str(v) for v in x_values],
        rotation=30,
        ha="right"
    )

    ax.set_yticks(range(len(y_values)))
    ax.set_yticklabels(
        [str(v) for v in y_values],
        rotation=-15
    )

    ax.set_zlabel(
        "Validation Accuracy",
        color=GOLD,
        labelpad=12
    )

    ax.set_zlim(
        stage1["val_accuracy"].min() - 0.01,
        stage1["val_accuracy"].max() + 0.01
    )

    ax.view_init(elev=28, azim=-135)

    if len(legend_handles) <= 8:
        ax.legend(
            handles=legend_handles,
            loc="upper left",
            bbox_to_anchor=(1.02, 1),
            fontsize=8
        )

    else:
        fig.legend(
            handles=legend_handles,
            loc="lower center",
            ncol=2,
            fontsize=8
        )

    fig.tight_layout()

    save_plot(
        fig,
        f"3d_{family}_{param_x}_vs_{param_y}.png"
    )


# ----------------------------------------------------------
# 4A. Generate every pair of parameters for each family
# ----------------------------------------------------------

for family in families:

    parameter_pairs = list(
        itertools.combinations(PARAMETERS[family], 2)
    )

    for param_x, param_y in parameter_pairs:

        print(
            f"Generating 3D plot: "
            f"{family} | {param_x} vs {param_y}"
        )

        plot_parameter_surfaces(
            family,
            param_x,
            param_y
        )


# ==========================================================
# 5. Summary
# ==========================================================

print("\n" + "=" * 60)
print("BEST INDIVIDUAL DESCRIPTORS")
print("=" * 60)

for family in families:

    best_row = (
        stage1[stage1["family"] == family]
        .loc[lambda x: x["val_accuracy"].idxmax()]
    )

    print(
        f"\n{family.upper()}: "
        f"accuracy={best_row['val_accuracy']:.4f} | "
        f"features={int(best_row['feature_count'])} | "
        f"cost={best_row['cost_ms']:.2f} ms/image"
    )

    print(best_row["label"])


print("\n" + "=" * 60)
print("BEST COMBINED CONFIGURATION")
print("=" * 60)

best = stage2.loc[stage2["val_accuracy"].idxmax()]

print(f"Accuracy: {best['val_accuracy']:.4f}")
print(f"Features: {int(best['feature_count'])}")
print(f"Cost: {best['cost_ms']:.2f} ms/image")
print(best["summary"])


print("\n" + "=" * 60)
print("RECOMMENDED CONFIGURATION")
print("=" * 60)

config_path = os.path.join(
    RESULTS_DIR,
    "best_descriptor_config.json"
)

if os.path.exists(config_path):

    with open(config_path) as f:
        config = json.load(f)

    print(json.dumps(config["recommended"], indent=4))


print(f"\nAll plots saved in: {PLOT_DIR}")
print("Plot generation completed.")
