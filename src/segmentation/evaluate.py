
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import functional as TF

from src.segmentation.model import build_segmentation_model
from src.segmentation.dataset import IMAGE_SIZE


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NUM_CLASSES = 3

CLASS_NAMES = ["Pet", "Background", "Border"]

DATASET_DIR = Path("data/raw/oxford_iiit_pet")
IMAGE_DIR = DATASET_DIR / "images"
MASK_DIR = DATASET_DIR / "annotations" / "trimaps"
SPLIT_DIR = Path("data/splits")

BATCH_SIZE = 16
NUM_WORKERS = 0

# Oxford-IIIT Pet original trimap values:
# 1 = Pet, 2 = Background, 3 = Border


# --------------------------------------------------
# Dataset
# --------------------------------------------------

class PetSegmentationDataset(Dataset):

    def __init__(self, split_name):

        self.image_dir = IMAGE_DIR
        self.mask_dir = MASK_DIR

        split_file = SPLIT_DIR / f"{split_name}.txt"

        if not split_file.exists():
            raise FileNotFoundError(split_file)

        self.image_names = []

        with open(split_file, "r") as file:
            for line in file:

                parts = line.strip().split()

                if not parts:
                    continue

                # First column contains the image name/stem.
                image_name = Path(parts[0]).stem

                self.image_names.append(image_name)

        if not self.image_names:
            raise ValueError(
                f"No images found in split: {split_file}"
            )

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, index):

        image_name = self.image_names[index]

        image_path = self.image_dir / f"{image_name}.jpg"
        mask_path = self.mask_dir / f"{image_name}.png"

        if not image_path.exists():
            raise FileNotFoundError(image_path)

        if not mask_path.exists():
            raise FileNotFoundError(mask_path)

        # Load RGB image
        image = Image.open(image_path).convert("RGB")

        # Load original trimap mask
        mask = Image.open(mask_path)

        # Resize image using bilinear interpolation
        image = image.resize(
            (IMAGE_SIZE[1], IMAGE_SIZE[0]),
            Image.Resampling.BILINEAR
        )

        # Resize mask using nearest-neighbour interpolation
        mask = mask.resize(
            (IMAGE_SIZE[1], IMAGE_SIZE[0]),
            Image.Resampling.NEAREST
        )

        # Image tensor and ImageNet normalization
        image = TF.to_tensor(image)

        image = TF.normalize(
            image,
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

        # Convert original mask values 1, 2, 3
        # into class IDs 0, 1, 2.
        mask = np.array(mask, dtype=np.uint8)

        if not np.isin(mask, [1, 2, 3]).all():
            raise ValueError(
                f"Unexpected mask values in {mask_path}: "
                f"{np.unique(mask)}"
            )

        mask = mask.astype(np.int64) - 1

        mask = torch.from_numpy(mask)

        return image, mask


# --------------------------------------------------
# Model loading
# --------------------------------------------------

def load_model(checkpoint_path):

    model = build_segmentation_model(
        num_classes=NUM_CLASSES,
        pretrained=False
    ).to(DEVICE)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("\nLoaded checkpoint:", checkpoint_path)

    if "epoch" in checkpoint:
        print("Best epoch:", checkpoint["epoch"])

    if "val_mean_iou" in checkpoint:
        print(
            "Checkpoint validation mIoU:",
            f"{checkpoint['val_mean_iou']:.4f}"
        )

    return model


# --------------------------------------------------
# Evaluation metrics
# --------------------------------------------------

def calculate_metrics(confusion_matrix):

    confusion_matrix = confusion_matrix.astype(np.float64)

    # Correctly classified pixels
    correct_pixels = np.diag(confusion_matrix).sum()

    total_pixels = confusion_matrix.sum()

    pixel_accuracy = (
        correct_pixels / total_pixels
        if total_pixels > 0 else 0.0
    )

    # Intersection over Union
    intersection = np.diag(confusion_matrix)

    ground_truth_pixels = confusion_matrix.sum(axis=1)

    predicted_pixels = confusion_matrix.sum(axis=0)

    union = (
        ground_truth_pixels
        + predicted_pixels
        - intersection
    )

    per_class_iou = np.divide(
        intersection,
        union,
        out=np.full(NUM_CLASSES, np.nan),
        where=union != 0
    )

    # Mean IoU across classes present in the evaluation set
    mean_iou = np.nanmean(per_class_iou)

    return {
        "pixel_accuracy": pixel_accuracy,
        "per_class_iou": per_class_iou,
        "mean_iou": mean_iou
    }


# --------------------------------------------------
# Evaluate one split
# --------------------------------------------------

def evaluate_split(model, split_name):

    dataset = PetSegmentationDataset(split_name)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda")
    )

    # Rows = ground truth, columns = predictions
    confusion_matrix = np.zeros(
        (NUM_CLASSES, NUM_CLASSES),
        dtype=np.int64
    )

    print(f"\nEvaluating {split_name.upper()}...")
    print("Number of images:", len(dataset))

    model.eval()

    with torch.inference_mode():

        for images, masks in loader:

            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            outputs = model(images)

            # Handle models that return a dictionary
            if isinstance(outputs, dict):
                outputs = outputs["out"]

            predictions = outputs.argmax(dim=1)

            # Accumulate confusion matrix over all pixels
            valid = (
                (masks >= 0)
                & (masks < NUM_CLASSES)
            )

            encoded = (
                NUM_CLASSES * masks[valid]
                + predictions[valid]
            )

            batch_confusion = torch.bincount(
                encoded,
                minlength=NUM_CLASSES ** 2
            ).reshape(NUM_CLASSES, NUM_CLASSES)

            confusion_matrix += (
                batch_confusion.cpu().numpy()
            )

    metrics = calculate_metrics(confusion_matrix)

    return metrics, confusion_matrix


# --------------------------------------------------
# Reporting
# --------------------------------------------------

def print_results(split_name, metrics):

    print("\n" + "=" * 55)
    print(f"{split_name.upper()} EVALUATION RESULTS")
    print("=" * 55)

    print(
        f"Pixel Accuracy : "
        f"{metrics['pixel_accuracy']:.4f}"
    )

    print(
        f"Mean IoU       : "
        f"{metrics['mean_iou']:.4f}"
    )

    print("\nPer-class IoU:")

    for class_name, iou in zip(
        CLASS_NAMES,
        metrics["per_class_iou"]
    ):

        print(f"{class_name:<15}: {iou:.4f}")

    print("=" * 55)


def save_results(results, confusion_matrices, output_dir):

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Summary metrics
    rows = []

    for split_name, metrics in results.items():

        row = {
            "Split": split_name.upper(),
            "Pixel Accuracy": metrics["pixel_accuracy"],
            "Mean IoU": metrics["mean_iou"]
        }

        for class_name, iou in zip(
            CLASS_NAMES,
            metrics["per_class_iou"]
        ):

            row[f"{class_name} IoU"] = iou

        rows.append(row)

    results_df = pd.DataFrame(rows)

    results_path = output_dir / "segmentation_metrics.csv"

    results_df.to_csv(
        results_path,
        index=False,
        float_format="%.6f"
    )

    # Save confusion matrices separately
    for split_name, matrix in confusion_matrices.items():

        matrix_df = pd.DataFrame(
            matrix,
            index=CLASS_NAMES,
            columns=CLASS_NAMES
        )

        matrix_df.index.name = "Ground Truth"

        matrix_df.to_csv(
            output_dir / f"{split_name}_confusion_matrix.csv"
        )

    print("\nSaved evaluation results:")
    print(results_path)


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Evaluate pet segmentation model on VAL and TEST."
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to the trained model checkpoint."
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/segmentation/evaluation"),
        help="Directory for evaluation results."
    )

    args = parser.parse_args()

    if not args.checkpoint.exists():
        raise FileNotFoundError(args.checkpoint)

    print("Device:", DEVICE)

    # Load trained model
    model = load_model(args.checkpoint)

    results = {}
    confusion_matrices = {}

    # Evaluate both required splits
    for split_name in ["val", "test"]:

        metrics, confusion_matrix = evaluate_split(
            model,
            split_name
        )

        results[split_name] = metrics

        confusion_matrices[split_name] = confusion_matrix

        print_results(split_name, metrics)

    # Save all results
    save_results(
        results,
        confusion_matrices,
        args.output
    )


if __name__ == "__main__":
    main()
