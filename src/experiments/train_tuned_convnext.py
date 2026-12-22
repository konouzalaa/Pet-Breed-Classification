import csv
import json
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW, SGD
from torch.utils.data import DataLoader

from src.models.classifiers import build_convnext_tiny
from src.models.dataset import get_datasets


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

SEED = 42

EPOCHS = 5
PATIENCE = 2

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

RESULTS_DIR = Path("results/classification")
TUNING_DIR = RESULTS_DIR / "convnext_tuning"

CONFIG_PATH = TUNING_DIR / "best_config.json"

CHECKPOINT_PATH = RESULTS_DIR / "convnext_tiny_tuned_best.pth"
HISTORY_PATH = RESULTS_DIR / "convnext_tiny_tuned_history.csv"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# REPRODUCIBILITY
# --------------------------------------------------

random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# --------------------------------------------------
# LOAD BEST HYPERPARAMETERS
# --------------------------------------------------

if not CONFIG_PATH.exists():
    raise FileNotFoundError(
        f"Best configuration not found: {CONFIG_PATH}\n"
        "Run the ConvNeXt random search first."
    )

with open(CONFIG_PATH, "r") as f:
    BEST_CONFIG = json.load(f)


BATCH_SIZE = BEST_CONFIG["batch_size"]
LEARNING_RATE = BEST_CONFIG["learning_rate"]
WEIGHT_DECAY = BEST_CONFIG["weight_decay"]
OPTIMIZER_NAME = BEST_CONFIG["optimizer"]
LABEL_SMOOTHING = BEST_CONFIG["label_smoothing"]


# --------------------------------------------------
# OPTIMIZER
# --------------------------------------------------

def make_optimizer(model):

    if OPTIMIZER_NAME == "AdamW":

        return AdamW(
            model.parameters(),
            lr=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY,
        )

    elif OPTIMIZER_NAME == "SGD":

        return SGD(
            model.parameters(),
            lr=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY,
            momentum=0.9,
        )

    else:
        raise ValueError(
            f"Unsupported optimizer: {OPTIMIZER_NAME}"
        )


# --------------------------------------------------
# RUN EPOCH
# --------------------------------------------------

def run_epoch(model, loader, criterion, optimizer=None):

    training = optimizer is not None

    if training:
        model.train()
    else:
        model.eval()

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

            predictions = outputs.argmax(dim=1)

            total_correct += (
                predictions == labels
            ).sum().item()

            total_samples += batch_size

    average_loss = total_loss / total_samples

    accuracy = total_correct / total_samples

    elapsed_time = time.time() - start_time

    return average_loss, accuracy, elapsed_time


# --------------------------------------------------
# MAIN TRAINING
# --------------------------------------------------

def main():

    print("\n" + "=" * 70)
    print("FINAL CONVNEXT-TINY TRAINING")
    print("=" * 70)

    print("\nSELECTED CONFIGURATION")

    print("Device:", DEVICE)
    print("Selected trial:", BEST_CONFIG["trial"])
    print("Batch size:", BATCH_SIZE)
    print("Maximum epochs:", EPOCHS)
    print("Learning rate:", LEARNING_RATE)
    print("Weight decay:", WEIGHT_DECAY)
    print("Optimizer:", OPTIMIZER_NAME)
    print("Label smoothing:", LABEL_SMOOTHING)
    print("Early stopping patience:", PATIENCE)

    print(
        "\nRandom-search validation accuracy:",
        f"{BEST_CONFIG['best_val_accuracy']:.4f}"
    )

    print(
        "Random-search validation loss:",
        f"{BEST_CONFIG['best_val_loss']:.4f}"
    )

    # --------------------------------------------------
    # LOAD DATASETS
    # --------------------------------------------------

    print("\nLoading datasets...")

    train_dataset, val_dataset = get_datasets()

    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    # --------------------------------------------------
    # INITIALIZE FRESH PRETRAINED MODEL
    # --------------------------------------------------

    print("\nInitializing fresh pretrained ConvNeXt-Tiny...")

    model = build_convnext_tiny(
        num_classes=37,
        pretrained=True,
    ).to(DEVICE)

    optimizer = make_optimizer(model)

    criterion = nn.CrossEntropyLoss(
        label_smoothing=LABEL_SMOOTHING
    )

    # --------------------------------------------------
    # TRAINING STATE
    # --------------------------------------------------

    best_val_loss = float("inf")
    best_val_accuracy = 0.0
    best_epoch = 0

    epochs_without_improvement = 0

    history = []

    total_start_time = time.time()

    # --------------------------------------------------
    # TRAINING LOOP
    # --------------------------------------------------

    for epoch in range(1, EPOCHS + 1):

        print("\n" + "-" * 70)
        print(f"EPOCH {epoch}/{EPOCHS}")
        print("-" * 70)

        # Training
        train_loss, train_accuracy, train_time = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
        )

        # Validation
        val_loss, val_accuracy, val_time = run_epoch(
            model,
            val_loader,
            criterion,
        )

        # Record epoch results
        epoch_results = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "train_time_seconds": train_time,
            "val_time_seconds": val_time,
        }

        history.append(epoch_results)

        # Display metrics
        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Train Accuracy: {train_accuracy:.4f}"
        )

        print(
            f"Val Loss:   {val_loss:.4f} | "
            f"Val Accuracy: {val_accuracy:.4f}"
        )

        print(
            f"Training Time: {train_time / 60:.2f} min | "
            f"Validation Time: {val_time / 60:.2f} min"
        )

        # --------------------------------------------------
        # CHECKPOINT SELECTION
        # --------------------------------------------------

        if val_loss < best_val_loss:

            best_val_loss = val_loss
            best_val_accuracy = val_accuracy
            best_epoch = epoch

            epochs_without_improvement = 0

            torch.save(
                model.state_dict(),
                CHECKPOINT_PATH,
            )

            print("\nNew best model saved.")

        else:

            epochs_without_improvement += 1

            print(
                "\nNo validation loss improvement."
                f" ({epochs_without_improvement}/{PATIENCE})"
            )

        # --------------------------------------------------
        # EARLY STOPPING
        # --------------------------------------------------

        if epochs_without_improvement >= PATIENCE:

            print("\nEarly stopping triggered.")

            break

    # --------------------------------------------------
    # SAVE TRAINING HISTORY
    # --------------------------------------------------

    with open(HISTORY_PATH, "w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=history[0].keys(),
        )

        writer.writeheader()
        writer.writerows(history)

    total_time = time.time() - total_start_time

    # --------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("FINAL TRAINING COMPLETE")
    print("=" * 70)

    print("\nBest Epoch:", best_epoch)

    print(f"Best Validation Loss: {best_val_loss:.4f}")

    print(f"Best Validation Accuracy: {best_val_accuracy:.4f}")

    print(
        f"Total Training Time: {total_time / 60:.2f} minutes"
    )

    print("\nSaved Artifacts:")

    print("Best checkpoint:", CHECKPOINT_PATH)
    print("Training history:", HISTORY_PATH)

    print("\nSelected Hyperparameters:")

    print(json.dumps(BEST_CONFIG, indent=4))

    print("\nOriginal pretrained weights were used.")
    print("Random-search checkpoints were not loaded.")

    print("=" * 70)


# --------------------------------------------------
# ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    main()