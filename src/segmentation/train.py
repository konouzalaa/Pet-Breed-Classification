
import csv
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.segmentation.dataset import PetSegmentationDataset
from src.segmentation.model import build_segmentation_model


# ============================================================
# Configuration
# ============================================================

BATCH_SIZE = 8
EPOCHS = 10
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
PATIENCE = 3
NUM_CLASSES = 3

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# GPU optimizations
USE_AMP = DEVICE.type == "cuda"
PIN_MEMORY = DEVICE.type == "cuda"
CHANNELS_LAST = False

RESULTS_DIR = Path("results/segmentation")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Unique checkpoint per training run
RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")

CHECKPOINT_PATH = (
    RESULTS_DIR / f"unet_resnet34_best_{RUN_ID}.pth"
)

TEMP_CHECKPOINT_PATH = (
    RESULTS_DIR / f"unet_resnet34_best_{RUN_ID}.tmp"
)

CSV_PATH = RESULTS_DIR / "training_history.csv"


# ============================================================
# GPU Configuration
# ============================================================

if DEVICE.type == "cuda":

    torch.backends.cudnn.benchmark = True

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    torch.set_float32_matmul_precision("high")


# ============================================================
# Metrics
# ============================================================

def calculate_metrics(predictions, targets):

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

    pixel_accuracy = (
        intersection.sum() / confusion.sum().clamp(min=1)
    )

    return iou, pixel_accuracy


# ============================================================
# Training / Validation Epoch
# ============================================================

def run_epoch(model, loader, criterion, optimizer=None, scaler=None):

    training = optimizer is not None

    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_samples = 0

    confusion = torch.zeros(
        NUM_CLASSES,
        NUM_CLASSES,
        dtype=torch.int64,
        device=DEVICE
    )

    start_time = time.time()

    for images, masks in loader:

        # ----------------------------------------------------
        # Data transfer
        # ----------------------------------------------------

        images = images.to(
            DEVICE,
            non_blocking=PIN_MEMORY
        )

        masks = masks.to(
            DEVICE,
            dtype=torch.long,
            non_blocking=PIN_MEMORY
        )

        if CHANNELS_LAST:
            images = images.contiguous(
                memory_format=torch.channels_last
            )

        if training:
            optimizer.zero_grad(set_to_none=True)

        # ----------------------------------------------------
        # Forward pass
        # ----------------------------------------------------

        with torch.set_grad_enabled(training):

            with torch.autocast(
                device_type=DEVICE.type,
                dtype=torch.float16,
                enabled=USE_AMP
            ):

                outputs = model(images)
                loss = criterion(outputs, masks)

            # ------------------------------------------------
            # Backpropagation
            # ------------------------------------------------

            if training:

                if USE_AMP:

                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()

                else:

                    loss.backward()
                    optimizer.step()

        # ----------------------------------------------------
        # Metrics
        # ----------------------------------------------------

        predictions = outputs.argmax(dim=1)

        batch_size = images.size(0)

        total_loss += loss.detach().item() * batch_size
        total_samples += batch_size

        confusion += torch.bincount(
            masks.reshape(-1) * NUM_CLASSES
            + predictions.reshape(-1),
            minlength=NUM_CLASSES * NUM_CLASSES
        ).reshape(NUM_CLASSES, NUM_CLASSES)

    # --------------------------------------------------------
    # Epoch results
    # --------------------------------------------------------

    average_loss = total_loss / max(total_samples, 1)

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


# ============================================================
# Checkpoint Saving
# ============================================================

def save_checkpoint(model, optimizer, scaler, epoch, val_metrics):

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "val_loss": val_metrics["loss"],
        "val_mean_iou": val_metrics["mean_iou"]
    }

    # Save to a temporary file first
    torch.save(
        checkpoint,
        TEMP_CHECKPOINT_PATH
    )

    # Atomically replace the destination file
    TEMP_CHECKPOINT_PATH.replace(CHECKPOINT_PATH)


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 60)
    print("SEMANTIC SEGMENTATION - RESNET34 U-NET")
    print("=" * 60)

    print("Device:", DEVICE)
    print("Mixed precision:", USE_AMP)
    print("Batch size:", BATCH_SIZE)
    print("Workers: 0")

    if DEVICE.type == "cuda":

        print("GPU:", torch.cuda.get_device_name(0))

    # --------------------------------------------------------
    # Load datasets
    # --------------------------------------------------------

    print("\nLoading datasets...")

    train_dataset = PetSegmentationDataset("train")
    val_dataset = PetSegmentationDataset("val")

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=PIN_MEMORY
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=PIN_MEMORY
    )

    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))

    # --------------------------------------------------------
    # Build model
    # --------------------------------------------------------

    print("\nBuilding model...")

    model = build_segmentation_model(
        num_classes=NUM_CLASSES,
        pretrained=True
    ).to(DEVICE)

    if CHANNELS_LAST:
        model = model.to(
            memory_format=torch.channels_last
        )

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=USE_AMP
    )

    # --------------------------------------------------------
    # Training state
    # --------------------------------------------------------

    best_val_loss = float("inf")
    best_epoch = 0

    epochs_without_improvement = 0

    history = []

    # --------------------------------------------------------
    # Training loop
    # --------------------------------------------------------

    for epoch in range(1, EPOCHS + 1):

        print("\n" + "-" * 60)
        print(f"Epoch {epoch}/{EPOCHS}")
        print("-" * 60)

        # Training
        train_metrics = run_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler
        )

        # Validation
        val_metrics = run_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion
        )

        # ----------------------------------------------------
        # Record history
        # ----------------------------------------------------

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

            "train_time_seconds": train_metrics["time_seconds"],
            "val_time_seconds": val_metrics["time_seconds"]
        }

        history.append(row)

        # ----------------------------------------------------
        # Display results
        # ----------------------------------------------------

        print(
            f"Train Loss: {train_metrics['loss']:.4f} | "
            f"Train mIoU: {train_metrics['mean_iou']:.4f} | "
            f"Train Acc: {train_metrics['pixel_accuracy']:.4f}"
        )

        print(
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"Val mIoU: {val_metrics['mean_iou']:.4f} | "
            f"Val Acc: {val_metrics['pixel_accuracy']:.4f}"
        )

        print(
            f"Class IoU - Pet: {val_metrics['pet_iou']:.4f} | "
            f"Background: {val_metrics['background_iou']:.4f} | "
            f"Border: {val_metrics['border_iou']:.4f}"
        )

        print(
            f"Train time: {train_metrics['time_seconds']:.2f}s | "
            f"Val time: {val_metrics['time_seconds']:.2f}s"
        )

        # ----------------------------------------------------
        # Save best checkpoint
        # ----------------------------------------------------

        if val_metrics["loss"] < best_val_loss:

            best_val_loss = val_metrics["loss"]
            best_epoch = epoch

            epochs_without_improvement = 0

            save_checkpoint(
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                epoch=epoch,
                val_metrics=val_metrics
            )

            print("Best checkpoint saved:", CHECKPOINT_PATH.name)

        else:

            epochs_without_improvement += 1

            print(
                "No improvement:",
                epochs_without_improvement,
                "/",
                PATIENCE
            )

        # ----------------------------------------------------
        # Early stopping
        # ----------------------------------------------------

        if epochs_without_improvement >= PATIENCE:

            print("\nEarly stopping.")
            break

    # --------------------------------------------------------
    # Save training history
    # --------------------------------------------------------

    if history:

        with open(
            CSV_PATH,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=history[0].keys()
            )

            writer.writeheader()
            writer.writerows(history)

    # --------------------------------------------------------
    # Final results
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)

    print("Best epoch:", best_epoch)
    print("Best validation loss:", best_val_loss)

    print("Checkpoint:", CHECKPOINT_PATH)
    print("History:", CSV_PATH)


if __name__ == "__main__":
    main()
