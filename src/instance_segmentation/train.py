
from pathlib import Path
import csv
import time
import torch
from torch.utils.data import DataLoader
from torchmetrics.detection.mean_ap import MeanAveragePrecision

from src.instance_segmentation.dataset import PetInstanceDataset
from src.instance_segmentation.model import build_model

MODEL_VARIANT = "pet_border"


ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results" / "instance_segmentation"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 2
MAX_EPOCHS = 3 #5
PATIENCE = 2
LEARNING_RATES = [0.0005]#, 0.001, 0.005]
WEIGHT_DECAY = 0.0005
NUM_WORKERS = 8
PIN_MEMORY = True


def collate_fn(batch):
    return tuple(zip(*batch))


def move_targets_to_device(targets, device):
    return [
        {key: value.to(device) for key, value in target.items()}
        for target in targets
    ]


def create_loaders():
    train_dataset = PetInstanceDataset("train")
    val_dataset = PetInstanceDataset("val")

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn,
        pin_memory=True,
        persistent_workers=NUM_WORKERS > 0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn,
        pin_memory=True,
        persistent_workers=NUM_WORKERS > 0,
    )

    return train_loader, val_loader


@torch.no_grad()
def validate(model, loader, device):
    model.eval()

    box_metric = MeanAveragePrecision(iou_type="bbox")
    mask_metric = MeanAveragePrecision(iou_type="segm")

    for images, targets in loader:
        images = [
            image.to(device, non_blocking=True)
            for image in images
        ]

        targets = [
            {
                key: value.to(device, non_blocking=True)
                for key, value in target.items()
            }
            for target in targets
        ]

        outputs = model(images)

        box_predictions = []
        mask_predictions = []
        box_targets = []
        mask_targets = []

        for output, target in zip(outputs, targets):
            scores = output["scores"]
            keep = scores >= 0.5

            boxes = output["boxes"][keep].cpu()
            labels = output["labels"][keep].cpu()
            scores = scores[keep].cpu()

            masks = output["masks"][keep].squeeze(1)
            masks = (masks >= 0.5).cpu()

            box_predictions.append({
                "boxes": boxes,
                "scores": scores,
                "labels": labels,
            })

            mask_predictions.append({
                "masks": masks,
                "scores": scores,
                "labels": labels,
            })

            gt_boxes = target["boxes"].cpu()
            gt_labels = target["labels"].cpu()
            gt_masks = target["masks"].bool().cpu()

            box_targets.append({
                "boxes": gt_boxes,
                "labels": gt_labels,
            })

            mask_targets.append({
                "masks": gt_masks,
                "labels": gt_labels,
            })

        box_metric.update(box_predictions, box_targets)
        mask_metric.update(mask_predictions, mask_targets)

    box_results = box_metric.compute()
    mask_results = mask_metric.compute()

    return {
        "box_map": box_results["map"].item(),
        "box_map_50": box_results["map_50"].item(),
        "mask_map": mask_results["map"].item(),
        "mask_map_50": mask_results["map_50"].item(),
    }


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    #total_loss = 0.0
    total_loss = torch.zeros((), device=device)

    for batch_index, (images, targets) in enumerate(loader, start=1):
        images = [image.to(device) for image in images]
        targets = move_targets_to_device(targets, device)

        loss_dict = model(images, targets)
        loss = sum(loss_value for loss_value in loss_dict.values())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        #total_loss += loss.item()
        total_loss += loss.detach()


        if batch_index % 100 == 0:
            print(
                f"    Batch {batch_index}/{len(loader)} "
                f"Loss: {loss.item():.4f}"
            )

    return (total_loss / max(len(loader), 1)).item()


def run_trial(trial_number, learning_rate, train_loader, val_loader, device):
    print("\n" + "=" * 65)
    print(f"TRIAL {trial_number}")
    print("Learning rate:", learning_rate)
    print("Batch size:", BATCH_SIZE)
    print("Weight decay:", WEIGHT_DECAY)
    print("=" * 65)

    model = build_model(pretrained=True).to(device)

    optimizer = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad],
        lr=learning_rate,
        momentum=0.9,
        weight_decay=WEIGHT_DECAY,
    )

    best_mask_map = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    history = []

    checkpoint_path = (
        RESULTS_DIR / f"maskrcnn_trial_{trial_number}_best_{MODEL_VARIANT}.pth"
    )

    for epoch in range(1, MAX_EPOCHS + 1):
        print(f"\nEpoch {epoch}/{MAX_EPOCHS}")
        start_time = time.time()

        train_loss = train_one_epoch(
            model, train_loader, optimizer, device
        )

        validation = validate(model, val_loader, device)
        epoch_time = (time.time() - start_time) / 60.0

        print(f"Train loss: {train_loss:.4f}")
        print(f"Box AP: {validation['box_map']:.4f}")
        print(f"Box AP@0.5: {validation['box_map_50']:.4f}")
        print(f"Mask AP: {validation['mask_map']:.4f}")
        print(f"Mask AP@0.5: {validation['mask_map_50']:.4f}")
        print(f"Epoch time: {epoch_time:.2f} minutes")

        history.append({
            "trial": trial_number,
            "epoch": epoch,
            "learning_rate": learning_rate,
            "train_loss": train_loss,
            **validation,
            "epoch_time_minutes": epoch_time,
        })

        if validation["mask_map"] > best_mask_map:
            best_mask_map = validation["mask_map"]
            best_epoch = epoch
            epochs_without_improvement = 0

            torch.save({
                "model_state_dict": model.state_dict(),
                "learning_rate": learning_rate,
                "best_epoch": best_epoch,
                "best_mask_map": best_mask_map,
            }, checkpoint_path)

            print("Saved new best checkpoint.")

        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            print("Early stopping.")
            break

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "trial": trial_number,
        "learning_rate": learning_rate,
        "best_epoch": best_epoch,
        "best_mask_map": best_mask_map,
        "checkpoint": str(checkpoint_path),
        "history": history,
    }


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    print("INSTANCE SEGMENTATION TRAINING")
    print("=" * 65)
    print("Device:", device)
    print("Batch size:", BATCH_SIZE)
    print("Maximum epochs per trial:", MAX_EPOCHS)

    train_loader, val_loader = create_loaders()

    all_trials = []
    all_history = []

    for trial_number, learning_rate in enumerate(
        LEARNING_RATES, start=1
    ):
        result = run_trial(
            trial_number,
            learning_rate,
            train_loader,
            val_loader,
            device,
        )

        all_trials.append(result)
        all_history.extend(result["history"])

    best_trial = max(
        all_trials,
        key=lambda result: result["best_mask_map"]
    )

    best_checkpoint = torch.load(
        best_trial["checkpoint"],
        map_location="cpu",
        weights_only=False,
    )


    final_checkpoint_path = (
        RESULTS_DIR / f"maskrcnn_best_{MODEL_VARIANT}.pth"
    )

    torch.save(best_checkpoint, final_checkpoint_path)

    # Save trial summary.
    trial_csv = RESULTS_DIR / f"tuning_results_{MODEL_VARIANT}.csv"

    with open(trial_csv, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "trial",
                "learning_rate",
                "best_epoch",
                "best_mask_map",
                "checkpoint",
            ],
        )
        writer.writeheader()

        for result in all_trials:
            writer.writerow({
                key: result[key]
                for key in writer.fieldnames
            })

    # Save epoch history.
    history_csv = RESULTS_DIR / f"training_history_{MODEL_VARIANT}.csv"

    history_fields = [
        "trial",
        "epoch",
        "learning_rate",
        "train_loss",
        "box_map",
        "box_map_50",
        "mask_map",
        "mask_map_50",
        "epoch_time_minutes",
    ]

    with open(history_csv, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=history_fields)
        writer.writeheader()
        writer.writerows(all_history)

    print("\n" + "=" * 65)
    print("TUNING COMPLETE")
    print("Best trial:", best_trial["trial"])
    print("Best learning rate:", best_trial["learning_rate"])
    print("Best epoch:", best_trial["best_epoch"])
    print("Best validation mask AP:", best_trial["best_mask_map"])
    print("Final checkpoint:", final_checkpoint_path)
    print("Tuning results:", trial_csv)
    print("Training history:", history_csv)


if __name__ == "__main__":
    main()
