
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# --------------------------------------------------
# Configuration
# --------------------------------------------------

RESULTS_CSV = "results/preprocessing/preprocessing_results.csv"
PLOT_DIR = "results/preprocessing/plots"

os.makedirs(PLOT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")

df = pd.read_csv(RESULTS_CSV)

df["resolution"] = pd.Categorical(
    df["resolution"],
    categories=["64x64", "96x96", "128x128"],
    ordered=True
)

df["normalization"] = df["normalization"].map({
    True: "Enabled",
    False: "Disabled"
})

# --------------------------------------------------
# 1. Top 15 configurations
# --------------------------------------------------

top = df.nlargest(15, "val_accuracy").copy()

top["configuration"] = (
    top["filtering"] + " | " +
    top["contrast"] + " | " +
    top["normalization"] + " | " +
    top["resolution"].astype(str)
)

plt.figure(figsize=(12, 7))
sns.barplot(
    data=top,
    x="val_accuracy",
    y="configuration",
    hue="val_accuracy",
    palette="viridis",
    legend=False
)
plt.xlabel("Validation Accuracy")
plt.ylabel("Configuration")
plt.title("Top 15 Preprocessing Configurations")
plt.xlim(min(top["val_accuracy"])-0.01, max(top["val_accuracy"]) + 0.01)
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/top_configurations.png", dpi=300)
plt.close()

# --------------------------------------------------
# 2. Accuracy vs resolution
# --------------------------------------------------

plt.figure(figsize=(8, 5))
sns.boxplot(
    data=df,
    x="resolution",
    y="val_accuracy"
)
sns.stripplot(
    data=df,
    x="resolution",
    y="val_accuracy",
    color="black",
    alpha=0.35,
    size=3
)
plt.xlabel("Image Resolution")
plt.ylabel("Validation Accuracy")
plt.title("Effect of Image Resolution on Accuracy")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/resolution_impact.png", dpi=300)
plt.close()

# --------------------------------------------------
# 3. Filtering impact
# --------------------------------------------------

plt.figure(figsize=(8, 5))
sns.boxplot(
    data=df,
    x="filtering",
    y="val_accuracy"
)
plt.xlabel("Filtering Method")
plt.ylabel("Validation Accuracy")
plt.title("Effect of Filtering on Accuracy")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/filtering_impact.png", dpi=300)
plt.close()

# --------------------------------------------------
# 4. Contrast enhancement impact
# --------------------------------------------------

plt.figure(figsize=(8, 5))
sns.boxplot(
    data=df,
    x="contrast",
    y="val_accuracy"
)
plt.xlabel("Contrast Enhancement")
plt.ylabel("Validation Accuracy")
plt.title("Effect of Contrast Enhancement on Accuracy")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/contrast_impact.png", dpi=300)
plt.close()

# --------------------------------------------------
# 5. Normalization impact
# --------------------------------------------------

plt.figure(figsize=(7, 5))
sns.boxplot(
    data=df,
    x="normalization",
    y="val_accuracy"
)
plt.xlabel("Intensity Normalization")
plt.ylabel("Validation Accuracy")
plt.title("Effect of Intensity Normalization")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/normalization_impact.png", dpi=300)
plt.close()

# --------------------------------------------------
# 6. Filtering vs contrast heatmap
# --------------------------------------------------

heatmap_data = df.pivot_table(
    index="filtering",
    columns="contrast",
    values="val_accuracy",
    aggfunc="mean"
)

plt.figure(figsize=(8, 5))
sns.heatmap(
    heatmap_data,
    annot=True,
    fmt=".4f",
    cmap="viridis"
)
plt.title("Mean Accuracy: Filtering vs Contrast")
plt.xlabel("Contrast Enhancement")
plt.ylabel("Filtering Method")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/filtering_contrast_heatmap.png", dpi=300)
plt.close()

# --------------------------------------------------
# 7. Accuracy vs extraction time
# --------------------------------------------------

plt.figure(figsize=(9, 6))
sns.scatterplot(
    data=df,
    x="extraction_time_per_image",
    y="val_accuracy",
    hue="resolution",
    style="normalization",
    s=100
)
plt.xlabel("Feature Extraction Time per Image (s)")
plt.ylabel("Validation Accuracy")
plt.title("Accuracy vs Feature Extraction Time")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/accuracy_vs_time.png", dpi=300)
plt.close()

# --------------------------------------------------
# 8. Normalization and resolution interaction
# --------------------------------------------------

interaction = df.pivot_table(
    index="resolution",
    columns="normalization",
    values="val_accuracy",
    aggfunc="mean"
)

plt.figure(figsize=(7, 5))
sns.heatmap(
    interaction,
    annot=True,
    fmt=".4f",
    cmap="viridis"
)
plt.title("Resolution and Normalization Interaction")
plt.xlabel("Normalization")
plt.ylabel("Resolution")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/normalization_resolution_heatmap.png", dpi=300)
plt.close()




# --------------------------------------------------
# 9. 3D Surface Plots
# --------------------------------------------------

from scipy.interpolate import RegularGridInterpolator
from matplotlib import cm
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# GUI theme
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

filter_order = ["none", "mean", "gaussian", "median"]
resolution_order = ["64x64", "96x96", "128x128"]
contrast_methods = ["none", "equalization", "stretching"]
normalization_states = ["Disabled", "Enabled"]

filter_labels = {f: i for i, f in enumerate(filter_order)}
resolution_labels = {r: i for i, r in enumerate(resolution_order)}

contrast_colors = {
    "none": PURPLE,
    "equalization": PINK,
    "stretching": TEAL
}

normalization_colors = {
    "Disabled": PURPLE,
    "Enabled": GOLD
}

# Ensure Boolean normalization is represented consistently
df["normalization"] = df["normalization"].map({
    True: "Enabled",
    False: "Disabled",
    "True": "Enabled",
    "False": "Disabled",
    "Enabled": "Enabled",
    "Disabled": "Disabled"
})

# Shared accuracy scale
accuracy_norm = Normalize(
    vmin=df["val_accuracy"].min(),
    vmax=df["val_accuracy"].max()
)

# Smooth interpolation grid
x_fine = np.linspace(0, 2, 60)
y_fine = np.linspace(0, 3, 60)
X_fine, Y_fine = np.meshgrid(x_fine, y_fine)


def get_surface_data(contrast_method, normalization):

    subset = df[
        (df["contrast"] == contrast_method) &
        (df["normalization"] == normalization)
    ]

    matrix = subset.pivot_table(
        index="filtering",
        columns="resolution",
        values="val_accuracy",
        aggfunc="mean"
    ).reindex(
        index=filter_order,
        columns=resolution_order
    )

    Z = matrix.to_numpy(dtype=float)

    if np.isnan(Z).any():
        raise ValueError(
            f"Missing results for {contrast_method}, {normalization}"
        )

    interpolator = RegularGridInterpolator(
        (
            np.arange(len(filter_order)),
            np.arange(len(resolution_order))
        ),
        Z,
        method="linear"
    )

    points = np.column_stack([
        Y_fine.ravel(),
        X_fine.ravel()
    ])

    Z_fine = interpolator(points).reshape(X_fine.shape)

    return Z, Z_fine


def style_3d_axis(ax, title):

    ax.set_facecolor(CARD)
    ax.set_title(title, color=TEXT, pad=16, fontsize=12)

    ax.set_xlabel("Resolution", color=TEAL, labelpad=10)
    ax.set_ylabel("Filtering", color=PINK, labelpad=10)
    ax.set_zlabel("Validation Accuracy", color=GOLD, labelpad=10)

    ax.set_xticks(range(3))
    ax.set_xticklabels(resolution_order, color=MUTED)

    ax.set_yticks(range(4))
    ax.set_yticklabels(filter_order, color=MUTED)

    ax.tick_params(colors=MUTED)

    ax.xaxis.pane.set_facecolor(CARD_LIGHT)
    ax.yaxis.pane.set_facecolor(CARD_LIGHT)
    ax.zaxis.pane.set_facecolor(HEADER)

    ax.xaxis.pane.set_edgecolor(BORDER)
    ax.yaxis.pane.set_edgecolor(BORDER)
    ax.zaxis.pane.set_edgecolor(BORDER)

    ax.grid(True, color=BORDER, alpha=0.4)

    ax.set_zlim(
        df["val_accuracy"].min() - 0.01,
        df["val_accuracy"].max() + 0.01
    )


def setup_figure(fig, title):

    fig.patch.set_facecolor(BG)
    fig.suptitle(
        title,
        color=TEXT,
        fontsize=16,
        fontweight="bold",
        y=0.98
    )


def add_original_points(ax, Z):

    X_original, Y_original = np.meshgrid(
        range(3),
        range(4)
    )

    ax.scatter(
        X_original,
        Y_original,
        Z,
        color=TEXT,
        edgecolor=HEADER,
        linewidth=0.5,
        s=25,
        depthshade=False
    )


# --------------------------------------------------
# 9A. LOW-POLY SURFACES
# --------------------------------------------------

fig = plt.figure(figsize=(19, 7))
setup_figure(fig, "Low-Poly Preprocessing Surfaces")

for i, contrast_method in enumerate(contrast_methods):

    ax = fig.add_subplot(
        1, 3, i + 1,
        projection="3d"
    )

    for normalization in normalization_states:

        Z, _ = get_surface_data(
            contrast_method,
            normalization
        )

        X_original, Y_original = np.meshgrid(
            range(3),
            range(4)
        )

        ax.plot_surface(
            X_original,
            Y_original,
            Z,
            color=normalization_colors[normalization],
            alpha=0.72,
            edgecolor=TEXT,
            linewidth=0.8,
            antialiased=True
        )

        add_original_points(ax, Z)

    style_3d_axis(ax, f"Contrast: {contrast_method}")
    ax.view_init(elev=28, azim=-135)

legend = [
    Patch(facecolor=PURPLE, label="Normalization Disabled"),
    Patch(facecolor=GOLD, label="Normalization Enabled"),
    Line2D(
        [0], [0], marker="o", color=TEXT,
        markerfacecolor=TEXT, linestyle="None",
        label="Experimental measurements"
    )
]

fig.legend(
    handles=legend,
    loc="lower center",
    ncol=3,
    facecolor=CARD,
    edgecolor=BORDER,
    labelcolor=TEXT
)

plt.tight_layout(rect=[0, 0.09, 1, 0.94])

# 9A — Low-poly surfaces
fig.savefig(
    PLOT_DIR + "/3d_surfaces_low_poly.png",
    dpi=300,
    bbox_inches="tight"
)
fig.savefig(
    PLOT_DIR + "/3d_surfaces_low_poly_transparent.png",
    dpi=300,
    bbox_inches="tight",
    transparent=True
)
plt.close()


# --------------------------------------------------
# 9B. SMOOTH INTERPOLATED SURFACES
# --------------------------------------------------

fig = plt.figure(figsize=(19, 7))
setup_figure(fig, "Interpolated Preprocessing Surfaces")

for i, contrast_method in enumerate(contrast_methods):

    ax = fig.add_subplot(
        1, 3, i + 1,
        projection="3d"
    )

    for normalization in normalization_states:

        Z, Z_fine = get_surface_data(
            contrast_method,
            normalization
        )

        ax.plot_surface(
            X_fine,
            Y_fine,
            Z_fine,
            cmap=(
                cm.Purples if normalization == "Disabled"
                else cm.inferno
            ),
            norm=accuracy_norm,
            alpha=0.8,
            edgecolor="none",
            antialiased=True
        )

        add_original_points(
            ax,
            Z
        )

    style_3d_axis(ax, f"Contrast: {contrast_method}")
    ax.view_init(elev=30, azim=-135)

fig.legend(
    handles=legend,
    loc="lower center",
    ncol=3,
    facecolor=CARD,
    edgecolor=BORDER,
    labelcolor=TEXT
)

plt.tight_layout(rect=[0, 0.09, 1, 0.94])



# 9B — Interpolated surfaces
fig.savefig(
    PLOT_DIR + "/3d_surfaces_interpolated.png",
    dpi=300,
    bbox_inches="tight"
)
fig.savefig(
    PLOT_DIR + "/3d_surfaces_interpolated_transparent.png",
    dpi=300,
    bbox_inches="tight",
    transparent=True
)
plt.close()


# --------------------------------------------------
# 9C. ALL SIX SURFACES ON ONE AXES
# --------------------------------------------------

fig = plt.figure(figsize=(14, 11))
fig.patch.set_facecolor(BG)

ax = fig.add_subplot(111, projection="3d")

for contrast_method in contrast_methods:

    for normalization in normalization_states:

        Z, Z_fine = get_surface_data(
            contrast_method,
            normalization
        )

        # Contrast determines base hue.
        # Normalization determines opacity.
        ax.plot_surface(
            X_fine,
            Y_fine,
            Z_fine,
            color=contrast_colors[contrast_method],
            alpha=0.23 if normalization == "Disabled" else 0.48,
            edgecolor="none",
            antialiased=True
        )

        add_original_points(ax, Z)

style_3d_axis(ax, "All Preprocessing Configurations")
ax.view_init(elev=28, azim=-55)

combined_legend = [
    Patch(facecolor=PURPLE, label="No contrast enhancement"),
    Patch(facecolor=PINK, label="Histogram equalization"),
    Patch(facecolor=TEAL, label="Contrast stretching"),
    Patch(
        facecolor=TEXT, alpha=0.25,
        label="Normalization disabled"
    ),
    Patch(
        facecolor=TEXT, alpha=0.5,
        label="Normalization enabled"
    )
]

fig.legend(
    handles=combined_legend,
    loc="lower center",
    ncol=3,
    facecolor=CARD,
    edgecolor=BORDER,
    labelcolor=TEXT
)

plt.tight_layout(rect=[0, 0.12, 1, 0.94])


# Save all three 3D plots in both regular and transparent formats


# 9C — Combined surfaces
fig.savefig(
    PLOT_DIR + "/3d_surfaces_combined.png",
    dpi=300,
    bbox_inches="tight"
)
fig.savefig(
    PLOT_DIR + "/3d_surfaces_combined_transparent.png",
    dpi=300,
    bbox_inches="tight",
    transparent=True
)


plt.close()

print("Generated all three 3D plots successfully.")




# --------------------------------------------------
# Summary
# --------------------------------------------------

best = df.loc[df["val_accuracy"].idxmax()]

print("\n===== BEST CONFIGURATION =====")
print(best.to_string())

print(f"\nPlots saved in: {PLOT_DIR}")
