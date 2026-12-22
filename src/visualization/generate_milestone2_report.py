import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from matplotlib.patches import Patch


ROOT = Path(__file__).resolve().parents[2]
CLASS_DIR = ROOT / "results" / "classification"
SEG_DIR = ROOT / "results" / "segmentation"
INST_DIR = ROOT / "results" / "instance_segmentation"
OUT_DIR = ROOT / "results" / "milestone2"
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

BG = "#10142D"
HEADER = "#0A0E24"
CARD = "#1C2345"
BORDER = "#39436F"
PURPLE = "#9565FF"
PINK = "#FF5CA8"
TEAL = "#35D6C3"
GOLD = "#FFC857"
BLUE = "#5DA9E9"
TEXT = "#F4F2FF"
MUTED = "#A9B1D1"
MODEL_COLORS = {
    "resnet50": PURPLE,
    "vit_b16": PINK,
    "convnext_tiny": TEAL,
    "tuned_convnext_tiny": GOLD,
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
    "savefig.facecolor": BG,
})


def read_csv(path):
    return pd.read_csv(path) if path.exists() else None


def savefig(name):
    path = FIG_DIR / name
    plt.tight_layout()
    plt.savefig(path, dpi=220, bbox_inches="tight")
    plt.close()
    return path


def format_pct(value):
    return f"{100 * float(value):.2f}%"


def plot_training_curves():
    models = ["resnet50", "vit_b16", "convnext_tiny"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True)
    for model in models:
        history = read_csv(CLASS_DIR / f"{model}_history.csv")
        if history is None:
            continue
        color = MODEL_COLORS[model]
        label = model.replace("_", " ").upper()
        axes[0].plot(history["epoch"], history["train_loss"], "--", color=color, alpha=0.55)
        axes[0].plot(history["epoch"], history["val_loss"], "-", color=color, linewidth=2.2, label=label)
        axes[1].plot(history["epoch"], history["train_accuracy"], "--", color=color, alpha=0.55)
        axes[1].plot(history["epoch"], history["val_accuracy"], "-", color=color, linewidth=2.2, label=label)
    axes[0].set(title="Classifier Loss", xlabel="Epoch", ylabel="Cross-entropy loss")
    axes[1].set(title="Classifier Accuracy", xlabel="Epoch", ylabel="Accuracy")
    axes[0].grid(True)
    axes[1].grid(True)
    axes[1].legend(loc="lower right", ncol=1)
    fig.suptitle("Training and Validation Curves - Base Fine-tuning", fontsize=16, fontweight="bold")
    return savefig("classifier_training_curves.png")


def plot_tuned_history():
    history = read_csv(CLASS_DIR / "convnext_tiny_tuned_history.csv")
    if history is None:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(history["epoch"], history["train_loss"], "--", color=MUTED, label="Train")
    axes[0].plot(history["epoch"], history["val_loss"], "-", color=GOLD, linewidth=2.5, label="Validation")
    axes[1].plot(history["epoch"], history["train_accuracy"], "--", color=MUTED, label="Train")
    axes[1].plot(history["epoch"], history["val_accuracy"], "-", color=GOLD, linewidth=2.5, label="Validation")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(True)
        ax.legend()
    axes[0].set_ylabel("Cross-entropy loss")
    axes[1].set_ylabel("Accuracy")
    fig.suptitle("Tuned ConvNeXt-Tiny Training and Validation", fontsize=16, fontweight="bold")
    return savefig("tuned_convnext_training_curves.png")


def plot_classifier_comparison():
    comparison = read_csv(CLASS_DIR / "comparison" / "model_comparison_val.csv")
    if comparison is None:
        comparison = read_csv(CLASS_DIR / "model_comparison_val.csv")
    if comparison is None:
        return None

    knn = read_csv(CLASS_DIR / "knn_baseline_val.csv")
    knn_best = knn.iloc[0] if knn is not None and len(knn) else None
    labels = [m.replace("_", " ").title() for m in comparison["model"]]
    acc = comparison["accuracy"].tolist()
    colors = [MODEL_COLORS.get(m, BLUE) for m in comparison["model"]]
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(labels, acc, color=colors, width=0.65)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Validation Accuracy")
    ax.set_title("Classifier Comparison on Validation")
    ax.grid(axis="y")
    ax.bar_label(bars, labels=[format_pct(v) for v in acc], padding=5, color=TEXT, fontsize=10)
    if knn_best is not None:
        ax.axhline(float(knn_best["accuracy"]), color=MUTED, linestyle=":", linewidth=2,
                   label=f"Milestone 1 best k-NN: {format_pct(knn_best['accuracy'])}")
        ax.legend(loc="lower right")
    return savefig("classifier_comparison.png")


def plot_confusion_matrix(csv_path, title, name):
    if not csv_path.exists():
        return None

    raw = pd.read_csv(csv_path)

    if "Ground Truth" in raw.columns:
        arr = raw.drop(columns=["Ground Truth"]).to_numpy(dtype=float)
        labels = ["Pet", "Background", "Border"]
        is_37 = False
    else:
        arr = pd.read_csv(csv_path, header=None).to_numpy(dtype=float)
        is_37 = arr.shape == (37, 37)
        if is_37:
            train_split = pd.read_csv(
                ROOT / "data/splits/train.txt",
                sep=r"\s+",
                header=None,
            )
            breed_names = {}
            for _, row in train_split.iterrows():
                label = int(row.iloc[1]) - 1
                breed_names.setdefault(label, row.iloc[0].rsplit("_", 1)[0].replace("_", " "))
            labels = [breed_names[i] for i in range(37)]
        else:
            labels = [str(i) for i in range(arr.shape[0])]

    row_totals = np.maximum(arr.sum(axis=1, keepdims=True), 1)
    normalized = arr / row_totals

    fig, ax = plt.subplots(figsize=(12, 10) if is_37 else (7, 6))
    im = ax.imshow(normalized, cmap="magma", vmin=0.0, vmax=1.0)
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")

    ax.set_xticks(range(len(labels)), labels, rotation=90, ha="center", fontsize=7)
    ax.set_yticks(range(len(labels)), labels, fontsize=7)

    if not is_37:
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                percentage = normalized[i, j]
                text_color = "white" if percentage < 0.65 else "black"
                ax.text(
                    j,
                    i,
                    f"{int(arr[i, j]):,}\n{percentage:.1%}",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=9,
                    fontweight="bold",
                )

    colorbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label("Row-normalized proportion")
    colorbar.ax.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda value, pos: f"{value:.0%}")
    )
    ax.grid(False)
    return savefig(name)


def plot_tuning():
    tuning = read_csv(CLASS_DIR / "convnext_tuning" / "random_search_results.csv")
    if tuning is None:
        return None
    tuning = tuning.sort_values("trial")

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(tuning["trial"].astype(str), tuning["best_val_accuracy"],
                  color=[GOLD if r["trial"] == tuning.loc[tuning["best_val_accuracy"].idxmax(), "trial"] else PURPLE
                         for _, r in tuning.iterrows()])
    ax.set_ylim(max(0, tuning["best_val_accuracy"].min() - 0.05), 1)
    ax.set_xlabel("Random-search trial")
    ax.set_ylabel("Validation accuracy")
    ax.set_title("ConvNeXt-Tiny Random Search - 17 Trials")
    ax.grid(axis="y")
    ax.bar_label(bars, labels=[f"{v:.3f}" for v in tuning["best_val_accuracy"]],
                 rotation=90, padding=3, fontsize=7)
    savefig("convnext_tuning_trials.png")

    hyperparams = ["learning_rate", "weight_decay", "batch_size", "optimizer", "label_smoothing"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.ravel()
    for ax, param in zip(axes, hyperparams):
        grouped = tuning.groupby(param)["best_val_accuracy"].agg(["mean", "count"])
        x = [str(v) for v in grouped.index]
        bars = ax.bar(x, grouped["mean"], color=TEAL)
        ax.set_title(param.replace("_", " ").title())
        ax.set_ylabel("Mean VAL accuracy")
        ax.set_ylim(0, 1)
        ax.grid(axis="y")
        ax.tick_params(axis="x", labelrotation=25)
        ax.bar_label(bars, labels=[f"{v:.3f}" for v in grouped["mean"]], fontsize=8, padding=3)
    axes[-1].axis("off")
    fig.suptitle("Validation Accuracy by Tuned Hyperparameter", fontsize=16, fontweight="bold")
    return savefig("convnext_tuning_hyperparameters.png")


def plot_segmentation():
    history = read_csv(SEG_DIR / "training_history.csv")
    metrics = read_csv(SEG_DIR / "evaluation" / "segmentation_metrics.csv")
    if history is not None:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        axes[0].plot(history["epoch"], history["train_loss"], "--", color=MUTED, label="Train")
        axes[0].plot(history["epoch"], history["val_loss"], "-", color=PINK, linewidth=2.5, label="Validation")
        axes[1].plot(history["epoch"], history["train_mean_iou"], "--", color=MUTED)
        axes[1].plot(history["epoch"], history["val_mean_iou"], "-", color=TEAL, linewidth=2.5)
        axes[2].plot(history["epoch"], history["train_pixel_accuracy"], "--", color=MUTED)
        axes[2].plot(history["epoch"], history["val_pixel_accuracy"], "-", color=GOLD, linewidth=2.5)
        for ax in axes:
            ax.set_xlabel("Epoch")
            ax.grid(True)
        axes[0].set(ylabel="Cross-entropy loss")
        axes[1].set(ylabel="Mean IoU")
        axes[2].set(ylabel="Pixel accuracy")
        axes[0].legend()
        fig.suptitle("U-Net (ResNet-34) Training and Validation", fontsize=16, fontweight="bold")
        savefig("segmentation_training_curves.png")
    if metrics is not None:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        val = metrics[metrics["Split"] == "VAL"].iloc[0]
        test = metrics[metrics["Split"] == "TEST"].iloc[0]
        classes = ["Pet", "Background", "Border"]
        val_iou = [val["Pet IoU"], val["Background IoU"], val["Border IoU"]]
        test_iou = [test["Pet IoU"], test["Background IoU"], test["Border IoU"]]
        x = np.arange(len(classes))
        axes[0].bar(x - 0.18, val_iou, 0.36, color=TEAL, label="VAL")
        axes[0].bar(x + 0.18, test_iou, 0.36, color=PINK, label="TEST")
        axes[0].set_xticks(x, classes)
        axes[0].set_ylim(0, 1)
        axes[0].set_ylabel("IoU")
        axes[0].set_title("Per-class IoU")
        axes[0].legend()
        axes[0].grid(axis="y")
        for i, (v, t) in enumerate(zip(val_iou, test_iou)):
            axes[0].text(i - 0.18, v + 0.02, f"{v:.3f}", ha="center", fontsize=8)
            axes[0].text(i + 0.18, t + 0.02, f"{t:.3f}", ha="center", fontsize=8)
        splits = ["VAL", "TEST"]
        mean_iou = [val["Mean IoU"], test["Mean IoU"]]
        pixel_acc = [val["Pixel Accuracy"], test["Pixel Accuracy"]]
        axes[1].bar(splits, mean_iou, color=[PURPLE, GOLD], width=0.55)
        axes[1].set_ylim(0, 1)
        axes[1].set_ylabel("Score")
        axes[1].set_title("Mean IoU and Pixel Accuracy")
        for i, v in enumerate(mean_iou):
            axes[1].text(i, v + 0.02, f"mIoU {v:.3f}\nPA {pixel_acc[i]:.3f}", ha="center", fontsize=9)
        fig.suptitle("Semantic Segmentation Results", fontsize=16, fontweight="bold")
        savefig("segmentation_results.png")
    return metrics


def plot_instance():
    tuning = read_csv(INST_DIR / "tuning_results_pet_only.csv")
    test_metrics = read_csv(INST_DIR / "test_metrics.csv")
    iou = read_csv(INST_DIR / "test_per_image_iou.csv")

    if tuning is not None:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(tuning["learning_rate"].astype(str), tuning["best_mask_map"], "o-",
                color=PINK, linewidth=2.5, markersize=9)
        ax.set_xlabel("Learning rate")
        ax.set_ylabel("Validation mask AP (0.5:0.95)")
        ax.set_title("Mask R-CNN Learning-rate Search")
        ax.set_ylim(0, 1)
        ax.grid(True)
        for x, y in zip(tuning["learning_rate"].astype(str), tuning["best_mask_map"]):
            ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center")
        savefig("maskrcnn_tuning.png")

    if test_metrics is not None:
        values = dict(zip(test_metrics["metric"], test_metrics["value"]))
        fig, ax = plt.subplots(figsize=(10, 5))
        names = ["Box AP@0.50", "Box AP@0.50:0.95", "Mask AP@0.50", "Mask AP@0.50:0.95"]
        vals = [values["box_AP_50"], values["box_AP_50_95"], values["mask_AP_50"], values["mask_AP_50_95"]]
        bars = ax.bar(names, vals, color=[PURPLE, BLUE, TEAL, GOLD])
        ax.set_ylim(0, 1)
        ax.set_ylabel("Average Precision")
        ax.set_title("Mask R-CNN TEST Results")
        ax.tick_params(axis="x", labelrotation=15)
        ax.grid(axis="y")
        ax.bar_label(bars, labels=[f"{v:.3f}" for v in vals], padding=4)
        savefig("maskrcnn_test_ap.png")

    if iou is not None:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.hist(iou["pet_iou"], bins=30, color=PINK, edgecolor=BG, alpha=0.9)
        ax.axvline(iou["pet_iou"].mean(), color=GOLD, linestyle="--",
                   label=f"Mean {iou['pet_iou'].mean():.3f}")
        ax.set_xlabel("Per-image pet mask IoU")
        ax.set_ylabel("Image count")
        ax.set_title("Mask R-CNN TEST Pet Mask IoU Distribution")
        ax.legend()
        ax.grid(axis="y")
        savefig("maskrcnn_pet_iou_distribution.png")
    return test_metrics, iou


def plot_accuracy_vs_cost():
    comparison = read_csv(CLASS_DIR / "comparison" / "model_comparison_val.csv")
    if comparison is None:
        comparison = read_csv(CLASS_DIR / "model_comparison_val.csv")
    if comparison is None:
        return None
    fig, ax = plt.subplots(figsize=(11, 6))
    for _, row in comparison.iterrows():
        color = MODEL_COLORS.get(row["model"], BLUE)
        ax.scatter(row["training_time_minutes"], row["accuracy"], s=140, color=color,
                   edgecolor=TEXT, linewidth=1, label=row["model"].replace("_", " ").title())
        ax.annotate(row["model"].replace("_", " ").title(),
                    (row["training_time_minutes"], row["accuracy"]),
                    xytext=(8, 7), textcoords="offset points", fontsize=9)
    ax.set_xlabel("Training time (minutes)")
    ax.set_ylabel("Validation accuracy")
    ax.set_title("Accuracy versus Cost - Advanced Classifiers")
    ax.set_ylim(0.75, 1.0)
    ax.grid(True)
    ax.legend(loc="lower right")
    return savefig("accuracy_vs_cost_classifiers.png")


def plot_combined_milestones_accuracy_cost():
    knn = read_csv(CLASS_DIR / "knn_baseline_val.csv")
    comparison = read_csv(CLASS_DIR / "comparison" / "model_comparison_val.csv")
    if comparison is None:
        comparison = read_csv(CLASS_DIR / "model_comparison_val.csv")

    fig, ax = plt.subplots(figsize=(12, 7))

    if knn is not None:
        ax.scatter(
            knn["inference_ms_per_image"],
            knn["accuracy"],
            s=22,
            color=MUTED,
            alpha=0.55,
            edgecolor="none",
            label="Milestone 1 k-NN configurations",
        )

    if comparison is not None:
        for _, row in comparison.iterrows():
            color = MODEL_COLORS.get(row["model"], BLUE)
            ax.scatter(
                row["inference_ms_per_image"],
                row["accuracy"],
                s=180,
                color=color,
                edgecolor=TEXT,
                linewidth=1.2,
                label=f"M2 {row['model'].replace('_', ' ').title()}",
            )

    ax.set_xlabel("VAL inference time (ms per image)")
    ax.set_ylabel("VAL accuracy")
    ax.set_title("Accuracy versus Cost - Milestones 1 and 2")
    ax.set_ylim(0, 1)
    ax.grid(True)
    ax.legend(loc="lower right", ncol=1)
    return savefig("accuracy_vs_cost_milestones.png")


def plot_classifier_resource_tradeoff():
    comparison = read_csv(CLASS_DIR / "comparison" / "model_comparison_val.csv")
    if comparison is None:
        comparison = read_csv(CLASS_DIR / "model_comparison_val.csv")
    if comparison is None:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for _, row in comparison.iterrows():
        color = MODEL_COLORS.get(row["model"], BLUE)
        label = row["model"].replace("_", " ").title()
        axes[0].scatter(row["model_size_mb"], row["accuracy"], s=170,
                        color=color, edgecolor=TEXT, label=label)
        axes[0].annotate(label, (row["model_size_mb"], row["accuracy"]),
                         xytext=(7, 6), textcoords="offset points", fontsize=9)
        axes[1].scatter(row["inference_ms_per_image"], row["accuracy"], s=170,
                        color=color, edgecolor=TEXT, label=label)
        axes[1].annotate(label, (row["inference_ms_per_image"], row["accuracy"]),
                         xytext=(7, 6), textcoords="offset points", fontsize=9)

    axes[0].set(xlabel="Checkpoint size (MB)", ylabel="VAL accuracy",
                title="Accuracy versus Model Size")
    axes[1].set(xlabel="Inference time (ms per image)", ylabel="VAL accuracy",
                title="Accuracy versus Inference Cost")
    for ax in axes:
        ax.set_ylim(0.75, 1)
        ax.grid(True)
    fig.suptitle("Advanced-Classifier Resource Trade-offs", fontsize=16, fontweight="bold")
    return savefig("classifier_resource_tradeoffs.png")


def plot_instance_training():
    history = read_csv(INST_DIR / "training_history_pet_only.csv")
    if history is None:
        return None

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for trial, trial_history in history.groupby("trial"):
        label = f"LR={trial_history['learning_rate'].iloc[0]:g}"
        axes[0].plot(trial_history["epoch"], trial_history["train_loss"], "o-", label=label)
        axes[1].plot(trial_history["epoch"], trial_history["box_map_50"], "o-", label=label)
        axes[2].plot(trial_history["epoch"], trial_history["mask_map_50"], "o-", label=label)

    axes[0].set(ylabel="Training loss", title="Training Loss")
    axes[1].set(ylabel="Box AP@0.50", title="Box AP@0.50 by Epoch")
    axes[2].set(ylabel="Mask AP@0.50", title="Mask AP@0.50 by Epoch")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(True)
    axes[0].legend()
    fig.suptitle("Mask R-CNN Learning-rate Trials", fontsize=16, fontweight="bold")
    return savefig("maskrcnn_training_curves.png")


def plot_segmentation_epoch_selection():
    history = read_csv(SEG_DIR / "training_history.csv")
    if history is None:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(history["epoch"], history["val_loss"], "o-", color=PINK, linewidth=2)
    axes[0].set(xlabel="Epoch", ylabel="VAL cross-entropy loss",
                title="VAL Loss and Epoch Selection")
    axes[0].grid(True)

    axes[1].plot(history["epoch"], history["val_mean_iou"], "o-", color=TEAL, linewidth=2)
    axes[1].plot(history["epoch"], history["val_pixel_accuracy"], "o-", color=GOLD, linewidth=2)
    axes[1].set(xlabel="Epoch", ylabel="VAL score",
                title="VAL mIoU and Pixel Accuracy")
    axes[1].grid(True)
    axes[1].legend(["Mean IoU", "Pixel accuracy"])

    fig.suptitle("Semantic Segmentation Epoch Selection", fontsize=16, fontweight="bold")
    return savefig("segmentation_epoch_selection.png")


def confusion_assets():
    paths = []
    for model in ["resnet50", "vit_b16", "convnext_tiny"]:
        cm_path = CLASS_DIR / f"{model}_val_confusion_matrix.csv"
        path = plot_confusion_matrix(
            cm_path,
            f"{model.replace('_', ' ').title()} - VAL Confusion Matrix",
            f"{model}_val_confusion_matrix.png",
        )
        if path:
            paths.append(path)
    cm_path = CLASS_DIR / "convnext_tuned_test_confusion_matrix.csv"
    path = plot_confusion_matrix(cm_path, "Tuned ConvNeXt-Tiny - TEST Confusion Matrix",
                                  "convnext_tuned_test_confusion_matrix.png")
    if path:
        paths.append(path)
    for split in ["val", "test"]:
        cm_path = SEG_DIR / "evaluation" / f"{split}_confusion_matrix.csv"
        title = f"U-Net - {split.upper()} Confusion Matrix"
        plot_confusion_matrix(cm_path, title, f"segmentation_{split}_confusion_matrix.png")


def write_report(class_comparison, seg_metrics, inst_test, inst_iou):
    knn = read_csv(CLASS_DIR / "knn_baseline_val.csv")
    knn_best = knn.iloc[0] if knn is not None and len(knn) else None
    tuning = read_csv(CLASS_DIR / "convnext_tuning" / "random_search_results.csv")
    best_config = json.loads((CLASS_DIR / "convnext_tuning" / "best_config.json").read_text()) if (
        CLASS_DIR / "convnext_tuning" / "best_config.json").exists() else None
    tuned_test = read_csv(CLASS_DIR / "convnext_tuned_test_results.csv")

    lines = [
        "# Pet Breed Classification - Milestone 2",
        "",
        "## Project summary",
        "",
        "This milestone fine-tunes and compares three ImageNet-pretrained breed classifiers, trains a U-Net encoder-decoder for trimap segmentation, and fine-tunes a COCO-pretrained Mask R-CNN for pet instance segmentation. The Milestone 1 splits and breed labels are preserved.",
        "",
        "## Shared experiment setup",
        "",
        "- Classification input: `224 x 224`",
        "- Classification split: unchanged TRAIN / VAL / TEST manifests",
        "- Shared base setting: AdamW, learning rate `1e-4`, weight decay `1e-4`, batch size `8`, 5 epochs, VAL-loss early stopping with patience `2`",
        "- Semantic segmentation input/mask: `256 x 256`; mask resize uses nearest-neighbour interpolation",
        "- Instance targets: pet-only trimap (`pet = 1`, border merged out of the instance mask)",
        "",
        "## End-to-end workflow",
        "",
        "```mermaid",
        "flowchart LR",
        "  A[Oxford-IIIT Pet Dataset] --> B[Existing TRAIN / VAL / TEST splits]",
        "  B --> C[224px classifier pipelines]",
        "  C --> C1[ResNet-50]",
        "  C --> C2[ViT-B/16]",
        "  C --> C3[ConvNeXt-Tiny]",
        "  C3 --> T[Random hyperparameter search]",
        "  B --> D[256px trimap labels]",
        "  D --> E[U-Net ResNet-34]",
        "  D --> F[Pet-only instance targets]",
        "  F --> G[Mask R-CNN ResNet-50 FPN]",
        "  E --> H[VAL / TEST evaluation]",
        "  G --> H",
        "```",
        "",
        "## 2.1 Advanced classifiers",
        "",
        "### Architecture diagrams",
        "",
        "#### ResNet-50",
        "```mermaid",
        "flowchart LR",
        "  I[224 RGB image] --> S[Stem convolution + pooling]",
        "  S --> B1[Stage 1: bottleneck blocks]",
        "  B1 --> B2[Stage 2]",
        "  B2 --> B3[Stage 3]",
        "  B3 --> B4[Stage 4]",
        "  B4 --> P[Global average pooling]",
        "  P --> H[37-way linear head]",
        "```",
        "",
        "#### ViT-B/16",
        "```mermaid",
        "flowchart LR",
        "  I[224 RGB image] --> P[16x16 patch embeddings]",
        "  P --> T[CLS token + positional embedding]",
        "  T --> E[12 transformer encoder blocks]",
        "  E --> C[CLS representation]",
        "  C --> H[37-way linear head]",
        "```",
        "",
        "#### ConvNeXt-Tiny",
        "```mermaid",
        "flowchart LR",
        "  I[224 RGB image] --> S[Patchify stem]",
        "  S --> C1[ConvNeXt stage 1]",
        "  C1 --> C2[Stage 2]",
        "  C2 --> C3[Stage 3]",
        "  C3 --> C4[Stage 4]",
        "  C4 --> P[Global pooling]",
        "  P --> H[37-way linear head]",
        "```",
        "",
        '<img src="results/milestone2/figures/classifier_resource_tradeoffs.png" width="900">',
        "",
        '<img src="results/milestone2/figures/accuracy_vs_cost_milestones.png" width="900">',
        "",
    ]

    if class_comparison is not None:
        lines += [
            "### Table 2.1 - classifier and M1 baseline comparison",
            "",
            "| Model | VAL accuracy | Macro-F1 | Parameters | Size (MB) | Training (s) | Inference (ms/image) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        if knn_best is not None:
            lines.append(
                f"| M1 best k-NN ({knn_best['feature_set']}, k={int(knn_best['k'])}, {knn_best['distance_metric']}) "
                f"| {knn_best['accuracy']:.4f} | {knn_best['macro_f1']:.4f} | - | - | - | {knn_best['inference_ms_per_image']:.3f} |"
            )
        for _, r in class_comparison.iterrows():
            lines.append(
                f"| {r['model']} | {r['accuracy']:.4f} | {r['macro_f1']:.4f} | "
                f"{int(r['total_parameters']):,} | {r['model_size_mb']:.2f} | "
                f"{r['training_time_seconds']:.1f} | {r['inference_ms_per_image']:.3f} |"
            )
        lines += [
            "",
            '<img src="results/milestone2/figures/classifier_comparison.png" width="900">',
            "",
            '<img src="results/milestone2/figures/classifier_training_curves.png" width="900">',
            "",
        ]

    lines += [
        "### Confusion matrices",
        "",
        '<img src="results/milestone2/figures/resnet50_val_confusion_matrix.png" width="700">',
        '<img src="results/milestone2/figures/vit_b16_val_confusion_matrix.png" width="700">',
        '<img src="results/milestone2/figures/convnext_tiny_val_confusion_matrix.png" width="700">',
        "",
        '<img src="results/milestone2/figures/accuracy_vs_cost_classifiers.png" width="900">',
        "",
        "## 2.2 Semantic segmentation",
        "",
        "The selected model is a U-Net with a torchvision-compatible ResNet-34 encoder. It was trained with 256 x 256 RGB inputs and 256 x 256 nearest-neighbour trimap masks using pixel-wise cross-entropy.",
        "",
        "### Settings and VAL choice",
        "",
        "| Setting | Value |",
        "|---|---|",
        "| Encoder | ResNet-34 pretrained |",
        "| Loss | Pixel-wise cross-entropy |",
        "| Learning rate | `1e-4` |",
        "| Weight decay | `1e-4` |",
        "| Batch size | `8` |",
        "| Epochs | `10` |",
        "| Early stopping | Patience `3` on VAL loss |",
        "",
        "The saved evidence tests epoch count as the VAL-selected setting from epoch 1 through 10; no alternative learning-rate or encoder configuration is recorded. Epoch 10 achieved the highest saved VAL mean IoU (`0.8008`) and pixel accuracy (`0.9351`).",
        "",
        '<img src="results/milestone2/figures/segmentation_epoch_selection.png" width="900">',
        "",
    ]

    if seg_metrics is not None:
        lines += ["### Table 2.2 - semantic segmentation metrics", "",
                  "| Split | Mean IoU | Pet IoU | Background IoU | Border IoU | Pixel accuracy |",
                  "|---|---:|---:|---:|---:|---:|"]
        for _, r in seg_metrics.iterrows():
            lines.append(f"| {r['Split']} | {r['Mean IoU']:.4f} | {r['Pet IoU']:.4f} | "
                         f"{r['Background IoU']:.4f} | {r['Border IoU']:.4f} | {r['Pixel Accuracy']:.4f} |")
        lines += [
            "",
            '<img src="results/milestone2/figures/segmentation_results.png" width="900">',
            "",
            '<img src="results/milestone2/figures/segmentation_training_curves.png" width="900">',
            "",
            '<img src="results/milestone2/figures/segmentation_epoch_selection.png" width="900">',
            "",
            '<img src="results/milestone2/figures/segmentation_val_confusion_matrix.png" width="650">',
            '<img src="results/milestone2/figures/segmentation_test_confusion_matrix.png" width="650">',
            "",
        ]

    lines += [
        "## 2.3 Instance segmentation",
        "",
        "Mask R-CNN uses COCO-pretrained ResNet-50 FPN weights and replaces the detector/mask heads for one pet class plus background. The pet target mask contains trimap pet pixels only; border pixels are not merged into the instance mask.",
        "",
    ]

    if inst_test is not None:
        values = dict(zip(inst_test["metric"], inst_test["value"]))
        lines += [
            "### VAL learning-rate search",
            "",
            "| Trial | Learning rate | Chosen epoch | VAL mask AP@0.50:0.95 |",
            "|---:|---:|---:|---:|",
        ]
        inst_tuning = read_csv(INST_DIR / "tuning_results_pet_only.csv")
        if inst_tuning is not None:
            for _, r in inst_tuning.iterrows():
                lines.append(
                    f"| {int(r['trial'])} | {r['learning_rate']:.4f} | "
                    f"{int(r['best_epoch'])} | {r['best_mask_map']:.4f} |"
                )
        lines += [
            "",
            "### Table 2.3 - instance segmentation TEST metrics",
            "",
            "| Metric | AP |",
            "|---|---:|",
            f"| Box AP @ IoU 0.50 | {values['box_AP_50']:.4f} |",
            f"| Box AP @ IoU 0.50:0.95 | {values['box_AP_50_95']:.4f} |",
            f"| Mask AP @ IoU 0.50 | {values['mask_AP_50']:.4f} |",
            f"| Mask AP @ IoU 0.50:0.95 | {values['mask_AP_50_95']:.4f} |",
            "",
            '<img src="results/milestone2/figures/maskrcnn_tuning.png" width="850">',
            "",
            '<img src="results/milestone2/figures/maskrcnn_training_curves.png" width="900">',
            "",
            '<img src="results/milestone2/figures/maskrcnn_test_ap.png" width="850">',
            "",
        ]
    if inst_iou is not None:
        semantic_pet_iou = seg_metrics.loc[seg_metrics["Split"] == "TEST", "Pet IoU"].iloc[0] if seg_metrics is not None else None
        instance_mean = inst_iou["pet_iou"].mean()
        lines += [
            "### TEST pet-mask comparison",
            "",
            "| Model | TEST pet IoU measure |",
            "|---|---:|",
        ]
        if semantic_pet_iou is not None:
            lines.append(f"| Semantic U-Net | Pixel-level class IoU: {semantic_pet_iou:.4f} |")
        lines.append(f"| Mask R-CNN | Mean per-image instance-mask IoU: {instance_mean:.4f} |")
        lines += [
            "",
            '<img src="results/milestone2/figures/maskrcnn_pet_iou_distribution.png" width="850">',
            "",
        ]

    lines += [
        "## 2.4 ConvNeXt-Tiny hyperparameter tuning",
        "",
        "ConvNeXt-Tiny was the best of the three base classifiers on VAL. A random search varied five hyperparameters for 17 completed trials; two epochs were used per trial.",
        "",
    ]
    if tuning is not None:
        lines += [
            "### Every random-search trial",
            "",
            "| Trial | Learning rate | Weight decay | Batch size | Optimizer | Label smoothing | Best epoch | VAL accuracy | Training (min) |",
            "|---:|---:|---:|---:|---|---:|---:|---:|---:|",
        ]
        for _, r in tuning.sort_values("trial").iterrows():
            lines.append(
                f"| {int(r['trial'])} | {r['learning_rate']:.6g} | {r['weight_decay']:.6g} | "
                f"{int(r['batch_size'])} | {r['optimizer']} | {r['label_smoothing']:.2f} | "
                f"{int(r['best_epoch'])} | {r['best_val_accuracy']:.4f} | {r['training_time_minutes']:.2f} |"
            )
        lines += [
            "",
            '<img src="results/milestone2/figures/convnext_tuning_trials.png" width="900">',
            "",
            '<img src="results/milestone2/figures/convnext_tuning_hyperparameters.png" width="900">',
            "",
        ]
    if best_config is not None:
        lines += [
            "### Chosen setting",
            "",
            "| Hyperparameter | Chosen value |",
            "|---|---|",
            f"| Learning rate | `{best_config['learning_rate']:.6g}` |",
            f"| Weight decay | `{best_config['weight_decay']:.6g}` |",
            f"| Batch size | `{best_config['batch_size']}` |",
            f"| Optimizer | `{best_config['optimizer']}` |",
            f"| Label smoothing | `{best_config['label_smoothing']:.2f}` |",
            f"| Selected trial | `{best_config['trial']}` |",
            f"| VAL accuracy | `{best_config['best_val_accuracy']:.4f}` |",
            "",
        ]
    if tuned_test is not None:
        r = tuned_test.iloc[0]
        lines += [
            "### One-time TEST result",
            "",
            "| TEST accuracy | TEST macro-F1 | TEST macro precision | TEST macro recall |",
            "|---:|---:|---:|---:|",
            f"| {r['accuracy']:.4f} | {r['macro_f1']:.4f} | {r['macro_precision']:.4f} | {r['macro_recall']:.4f} |",
            "",
            '<img src="results/milestone2/figures/convnext_tuned_test_confusion_matrix.png" width="850">',
            "",
            '<img src="results/milestone2/figures/tuned_convnext_training_curves.png" width="850">',
            "",
        ]
    else:
        lines += [
            "> TEST accuracy and macro-F1 are not yet saved. Run `python src/evaluation/evaluate_final_test.py` to evaluate the selected tuned checkpoint once, then rerun this generator.",
            "",
        ]

    lines += [
        "## Visual predictions",
        "",
        "The following assets are generated from the saved TEST predictions and original trimap annotations:",
        "",
        '<img src="results/milestone2/figures/segmentation_predictions.png" width="950">',
        "",
        '<img src="results/milestone2/figures/instance_predictions.png" width="950">',
        "",
        "## Reproducing the report visuals",
        "",
        "```powershell",
        "python -m src.evaluation.evaluate_final_test",
        "python -m src.visualization.generate_milestone2_report",
        "```",
        "",
        "All generated assets are stored under [`results/milestone2/`](../results/milestone2/) and embedded in this report with sized HTML `<img>` tags.",
    ]

    (ROOT / "report" / "milestone2.md").write_text("\n".join(lines), encoding="utf-8")


def generate_prediction_examples():
    try:
        subprocess.run(
            [sys.executable, "-m", "src.visualization.generate_semantic_predictions"],
            cwd=ROOT,
            check=True,
        )
    except Exception as exc:
        print(f"Semantic prediction examples skipped: {exc}")

    # Semantic examples from the U-Net checkpoint.
    # Instance examples from saved predictions and source test names.
    npz_path = INST_DIR / "test_predicted_masks.npz"
    if not npz_path.exists():
        return
    try:
        data = np.load(npz_path)
        image_ids = data["image_ids"]
        pred_masks = data["pred_masks"]
        split = pd.read_csv(ROOT / "data/splits/test.txt", sep=r"\s+", header=None)
        split_names = split.iloc[:, 0].tolist()
        mask_dir = ROOT / "data/raw/oxford_iiit_pet/annotations/trimaps"
        count = min(4, len(image_ids))
        fig, axes = plt.subplots(count, 3, figsize=(15, 4 * count))
        if count == 1:
            axes = np.array([axes])
        for row, index in enumerate(range(count)):
            image_id = int(image_ids[index])
            name = split_names[image_id] if image_id < len(split_names) else split_names[index]
            image_path = ROOT / "data/raw/oxford_iiit_pet/images" / f"{name}.jpg"
            gt_path = mask_dir / f"{name}.png"
            if not image_path.exists():
                continue
            image = np.array(Image.open(image_path).convert("RGB"))
            pred = pred_masks[index]
            gt = np.array(Image.open(gt_path).resize((256, 256), Image.Resampling.NEAREST))
            gt_pet = (gt == 1).astype(np.uint8)
            pred_resized = np.array(Image.fromarray(pred.astype(np.uint8)).resize(
                (image.shape[1], image.shape[0]), Image.Resampling.NEAREST
            ))

            gt_resized = np.array(Image.fromarray(gt_pet.astype(np.uint8)).resize(
                (image.shape[1], image.shape[0]), Image.Resampling.NEAREST
            ))

            overlay = image.astype(float).copy()
            overlay[pred_resized > 0] = 0.55 * overlay[pred_resized > 0] + 0.45 * np.array([255, 80, 80])

            axes[row, 0].imshow(image)
            axes[row, 0].set_title(f"Original - {name}")
            axes[row, 1].imshow(gt_resized, cmap="Greens", vmin=0, vmax=1)
            axes[row, 1].set_title("Ground Truth Pet Mask")
            axes[row, 2].imshow(overlay.astype(np.uint8))
            axes[row, 2].set_title("Mask R-CNN Prediction")
            for ax in axes[row]:
                ax.axis("off")
        fig.suptitle("Mask R-CNN: Predicted Pet Masks", fontsize=16, fontweight="bold")
        savefig("instance_predictions.png")
    except Exception as exc:
        print(f"Instance prediction examples skipped: {exc}")


def main():
    plot_training_curves()
    plot_tuned_history()
    plot_classifier_comparison()
    plot_classifier_resource_tradeoff()
    plot_combined_milestones_accuracy_cost()
    plot_tuning()
    seg_metrics = plot_segmentation()
    plot_segmentation_epoch_selection()
    inst_test, inst_iou = plot_instance()
    plot_instance_training()
    plot_accuracy_vs_cost()
    confusion_assets()
    generate_prediction_examples()

    print(f"Generated visuals: {FIG_DIR}")


if __name__ == "__main__":
    main()
