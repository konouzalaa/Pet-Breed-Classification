
import csv
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.models.classifiers import build_convnext_tiny
from src.models.dataset import get_datasets


# Best configuration from random search: Trial 2
BATCH_SIZE = 4
EPOCHS = 5
LEARNING_RATE = 3e-5
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1
PATIENCE = 2

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

RESULTS_DIR = Path("results/classification")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_PATH = RESULTS_DIR / "convnext_tiny_tuned_best.pth"
HISTORY_PATH = RESULTS_DIR / "convnext_tiny_tuned_history.csv"


def calculate_accuracy(outputs, labels):
    predictions = outputs.argmax(dim=1)
    return (predictions == labels).sum().item()


def run_epoch(model, loader, criterion, optimizer=None):

    training = optimizer is not None
    model.train() if training else model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    start_time = time.time()

    with torch.set_grad_enabled(training):

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            if training:
                optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            if training:
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size
            total_correct += calculate_accuracy(outputs, labels)
            total_samples += batch_size

    average_loss = total_loss / total_samples
    accuracy = total_correct / total_samples
    elapsed = time.time() - start_time

    return average_loss, accuracy, elapsed


def main():

    print("=" * 65)
    print("FINAL CONVNEXT-TINY TRAINING")
    print("=" * 65)

    print("Device:", DEVICE)
    print("Batch size:", BATCH_SIZE)
    print("Maximum epochs:", EPOCHS)
    print("Learning rate:", LEARNING_RATE)
    print("Weight decay:", WEIGHT_DECAY)
    print("Optimizer: AdamW")
    print("Label smoothing:", LABEL_SMOOTHING)

    print("\nLoading datasets...")

    train_dataset, val_dataset = get_datasets()

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))

    print("\nBuilding fresh pretrained ConvNeXt-Tiny...")

    model = build_convnext_tiny(
        num_classes=37,
        pretrained=True
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss(
        label_smoothing=LABEL_SMOOTHING
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    history = []

    total_start = time.time()

    for epoch in range(1, EPOCHS + 1):

        print(f"\nEpoch {epoch}/{EPOCHS}")

        train_loss, train_acc, train_time = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        val_loss, val_acc, val_time = run_epoch(
            model,
            val_loader,
            criterion
        )

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "train_time_seconds": train_time,
            "val_time_seconds": val_time
        }

        history.append(row)

        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.4f}"
        )

        print(
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f}"
        )

        print(
            f"Train Time: {train_time / 60:.2f} min | "
            f"Val Time: {val_time / 60:.2f} min"
        )

        if val_loss < best_val_loss:

            best_val_loss = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0

            torch.save(model.state_dict(), CHECKPOINT_PATH)

            print("Best checkpoint saved.")

        else:

            epochs_without_improvement += 1
            print("No validation loss improvement.")

        if epochs_without_improvement >= PATIENCE:
            print("\nEarly stopping.")
            break

    total_time = time.time() - total_start

    with open(HISTORY_PATH, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=history[0].keys()
        )

        writer.writeheader()
        writer.writerows(history)

    print("\n" + "=" * 65)
    print("FINAL CONVNEXT TRAINING COMPLETED")
    print("=" * 65)

    print("Best epoch:", best_epoch)
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Total training time: {total_time / 60:.2f} minutes")
    print("Checkpoint:", CHECKPOINT_PATH)
    print("History:", HISTORY_PATH)

    print("\nOriginal ConvNeXt checkpoint remains unchanged.")


if __name__ == "__main__":
    main()
