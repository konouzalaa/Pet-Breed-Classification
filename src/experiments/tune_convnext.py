
import csv
import itertools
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
N_TRIALS = 5
SEARCH_EPOCHS = 2
FINAL_EPOCHS = 5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

RESULTS_DIR = Path("results/classification/convnext_tuning")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# Five hyperparameters are searched.
SEARCH_SPACE = {
    "learning_rate": [3e-5, 1e-4, 3e-4],
    "weight_decay": [1e-5, 1e-4, 1e-3],
    "batch_size": [4, 8],
    "optimizer": ["AdamW", "SGD"],
    "label_smoothing": [0.0, 0.05, 0.1],
}


def generate_trials():
    keys = list(SEARCH_SPACE.keys())

    combinations = list(itertools.product(
        *[SEARCH_SPACE[key] for key in keys]
    ))

    selected = random.sample(combinations, N_TRIALS)

    return [
        dict(zip(keys, values))
        for values in selected
    ]


def make_optimizer(model, config):
    if config["optimizer"] == "AdamW":
        return AdamW(
            model.parameters(),
            lr=config["learning_rate"],
            weight_decay=config["weight_decay"],
        )

    return SGD(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
        momentum=0.9,
    )


def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None

    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    context = torch.enable_grad() if training else torch.no_grad()

    with context:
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
            total_correct += (
                outputs.argmax(dim=1) == labels
            ).sum().item()

            total_samples += batch_size

    return (
        total_loss / total_samples,
        total_correct / total_samples,
    )


def run_trial(trial_number, config, train_dataset, val_dataset):
    print("\n" + "=" * 65)
    print(f"TRIAL {trial_number}/{N_TRIALS}")
    print(config)
    print("=" * 65)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=0,
    )

    model = build_convnext_tiny(
        num_classes=37,
        pretrained=True,
    ).to(DEVICE)

    optimizer = make_optimizer(model, config)

    criterion = nn.CrossEntropyLoss(
        label_smoothing=config["label_smoothing"]
    )

    best_val_loss = float("inf")
    best_val_accuracy = 0.0
    best_epoch = 0

    history = []

    checkpoint_path = RESULTS_DIR / f"trial_{trial_number}_best.pth"

    start_time = time.time()

    for epoch in range(1, SEARCH_EPOCHS + 1):
        epoch_start = time.time()

        train_loss, train_accuracy = run_epoch(
            model, train_loader, criterion, optimizer
        )

        val_loss, val_accuracy = run_epoch(
            model, val_loader, criterion
        )

        epoch_time = time.time() - epoch_start

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "epoch_time_seconds": epoch_time,
        })

        print(
            f"Epoch {epoch}/{SEARCH_EPOCHS} | "
            f"Train Acc: {train_accuracy:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_accuracy:.4f} | "
            f"Time: {epoch_time / 60:.1f} min"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_accuracy = val_accuracy
            best_epoch = epoch

            torch.save(model.state_dict(), checkpoint_path)

    total_time = time.time() - start_time

    result = {
        "trial": trial_number,
        **config,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_accuracy": best_val_accuracy,
        "training_time_minutes": total_time / 60,
        "checkpoint": str(checkpoint_path),
    }

    history_path = RESULTS_DIR / f"trial_{trial_number}_history.csv"

    with open(history_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    del model, optimizer, train_loader, val_loader

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result



def main():
    print("CONVNEXT-TINY RANDOM SEARCH")
    print(f"Device: {DEVICE}")
    print(f"Trials: {N_TRIALS}")
    print(f"Epochs per trial: {SEARCH_EPOCHS}")

    print("\nLoading existing TRAIN and VAL datasets...")
    train_dataset, val_dataset = get_datasets()

    trials = generate_trials()

    progress_path = RESULTS_DIR / "trials_progress.json"

    # Recover completed trials.
    if progress_path.exists():
        with open(progress_path, "r") as f:
            results = json.load(f)
    else:
        results = []

    completed_trials = {r["trial"] for r in results}

    print(f"\nAlready completed: {sorted(completed_trials)}")

    # Run only trials that have not completed.
    for trial_number, config in enumerate(trials, start=1):

        if trial_number in completed_trials:
            print(f"\nSkipping completed trial {trial_number}")
            continue

        result = run_trial(
            trial_number,
            config,
            train_dataset,
            val_dataset,
        )

        results.append(result)

        with open(progress_path, "w") as f:
            json.dump(results, f, indent=4)

    # Sort all completed trials.
    results.sort(
        key=lambda x: (
            x["best_val_accuracy"],
            -x["best_val_loss"],
        ),
        reverse=True,
    )

    csv_path = RESULTS_DIR / "random_search_results.csv"

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    best = results[0]

    with open(RESULTS_DIR / "best_config.json", "w") as f:
        json.dump(best, f, indent=4)

    print("\n" + "=" * 65)
    print("RANDOM SEARCH COMPLETE")
    print("=" * 65)

    for result in results:
        print(
            f"Trial {result['trial']} | "
            f"Val Acc: {result['best_val_accuracy']:.4f} | "
            f"Val Loss: {result['best_val_loss']:.4f}"
        )

    print("\nBEST CONFIGURATION:")
    print(json.dumps(best, indent=4))

    print(f"\nResults: {csv_path}")
    print("Original ConvNeXt checkpoint was not modified.")

if __name__ == "__main__":
    main()
