
import csv
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.segmentation.dataset import PetSegmentationDataset
from src.segmentation.model import build_segmentation_model


# Configuration
BATCH_SIZE = 8
EPOCHS = 10
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
PATIENCE = 3
NUM_CLASSES = 3

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

RESULTS_DIR = Path("results/segmentation")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def calculate_metrics(predictions, targets):
    """
    Calculate pixel accuracy and IoU for each class.
    Classes: 0=pet, 1=background, 2=border.
    """

    predictions = predictions.reshape(-1)
    targets = targets.reshape(-1)

    confusion = torch.bincount(
        targets * NUM_CLASSES + predictions,
        minlength=NUM_CLASSES * NUM_CLASSES
    ).reshape(NUM_CLASSES, NUM_CLASSES)

    intersection = torch.diag(confusion).float()

    union = (
        confusion.sum(dim=0).float()
        + confusion.sum(dim=1).float()
        - intersection
    )

    iou = intersection / union.clamp(min=1)

    pixel_accuracy = intersection.sum() / confusion.sum().clamp(min=1)

    return iou, pixel_accuracy


def run_epoch(model, loader, criterion, optimizer=None):

    training = optimizer is not None
    model.train() if training else model.eval()

    total_loss = 0.0
    total_pixels = 0
    confusion = torch.zeros(
        NUM_CLASSES, NUM_CLASSES,
        dtype=torch.int64,
        device=DEVICE
    )

    start_time = time.time()

    for images, masks in loader:

        images = images.to(DEVICE)
        masks = masks.to(DEVICE).long()

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):

            outputs = model(images)
            loss = criterion(outputs, masks)

            if training:
                loss.backward()
                optimizer.step()

        predictions = outputs.argmax(dim=1)

        total_loss += loss.item() * images.size(0)
        total_pixels += images.size(0)

        confusion += torch.bincount(
            masks.reshape(-1) * NUM_CLASSES + predictions.reshape(-1),
            minlength=NUM_CLASSES * NUM_CLASSES
        ).reshape(NUM_CLASSES, NUM_CLASSES)

    average_loss = total_loss / total_pixels

    intersection = torch.diag(confusion).float()

    union = (
        confusion.sum(dim=0).float()
        + confusion.sum(dim=1).float()
        - intersection
    )

    class_iou = intersection / union.clamp(min=1)

    mean_iou = class_iou.mean().item()

    pixel_accuracy = (
        intersection.sum() / confusion.sum().clamp(min=1)
    ).item()

    elapsed = time.time() - start_time

    return {
        "loss": average_loss,
        "mean_iou": mean_iou,
        "pet_iou": class_iou[0].item(),
        "background_iou": class_iou[1].item(),
        "border_iou": class_iou[2].item(),
        "pixel_accuracy": pixel_accuracy,
        "time_seconds": elapsed
    }


def main():

    print("=" * 60)
    print("SEMANTIC SEGMENTATION - RESNET34 U-NET")
    print("=" * 60)

    print("Device:", DEVICE)

    print("\nLoading datasets...")

    train_dataset = PetSegmentationDataset("train")
    val_dataset = PetSegmentationDataset("val")

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )

    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))

    print("\nBuilding model...")

    model = build_segmentation_model(
        num_classes=NUM_CLASSES,
        pretrained=True
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    history = []

    for epoch in range(1, EPOCHS + 1):

        print(f"\nEpoch {epoch}/{EPOCHS}")

        train_metrics = run_epoch(
            model, train_loader, criterion, optimizer
        )

        val_metrics = run_epoch(
            model, val_loader, criterion
        )

        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_mean_iou": train_metrics["mean_iou"],
            "train_pixel_accuracy": train_metrics["pixel_accuracy"],
            "val_loss": val_metrics["loss"],
            "val_mean_iou": val_metrics["mean_iou"],
            "val_pet_iou": val_metrics["pet_iou"],
            "val_background_iou": val_metrics["background_iou"],
            "val_border_iou": val_metrics["border_iou"],
            "val_pixel_accuracy": val_metrics["pixel_accuracy"],
            "train_time_seconds": train_metrics["time_seconds"]
        }

        history.append(row)

        print(
            f"Train Loss: {train_metrics['loss']:.4f} | "
            f"Train mIoU: {train_metrics['mean_iou']:.4f}"
        )

        print(
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"Val mIoU: {val_metrics['mean_iou']:.4f} | "
            f"Val Pixel Acc: {val_metrics['pixel_accuracy']:.4f}"
        )

        if val_metrics["loss"] < best_val_loss:

            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            epochs_without_improvement = 0

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": best_val_loss,
                    "val_mean_iou": val_metrics["mean_iou"]
                },
                RESULTS_DIR / "unet_resnet34_best.pth"
            )

            print("Best model checkpoint saved.")

        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            print("\nEarly stopping.")
            break

    csv_path = RESULTS_DIR / "training_history.csv"

    with open(csv_path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    print("\nTraining complete.")
    print("Best epoch:", best_epoch)
    print("Best validation loss:", best_val_loss)
    print("Checkpoint:", RESULTS_DIR / "unet_resnet34_best.pth")
    print("History:", csv_path)


if __name__ == "__main__":
    main()
