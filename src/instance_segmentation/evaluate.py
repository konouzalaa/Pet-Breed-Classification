
from pathlib import Path
import csv
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchmetrics.detection.mean_ap import MeanAveragePrecision

from src.instance_segmentation.dataset import PetInstanceDataset
from src.instance_segmentation.model import build_model


ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results" / "instance_segmentation"
CHECKPOINT_PATH = RESULTS_DIR / "maskrcnn_best_pet_only.pth"

BATCH_SIZE = 2
NUM_WORKERS = 0
SCORE_THRESHOLD = 0.5


def collate_fn(batch):
    return tuple(zip(*batch))


@torch.no_grad()
def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("INSTANCE SEGMENTATION TEST EVALUATION")
    print("=" * 60)
    print("Device:", device)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}\n"
            "Run train.py first."
        )

    test_dataset = PetInstanceDataset("test")

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn,
    )

    model = build_model(pretrained=False)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    box_metric = MeanAveragePrecision(iou_type="bbox")
    mask_metric = MeanAveragePrecision(iou_type="segm")

    image_ids = []
    predicted_masks = []
    image_iou_results = []

    for batch_index, (images, targets) in enumerate(test_loader, start=1):
        images = [image.to(device) for image in images]
        outputs = model(images)

        box_predictions = []
        mask_predictions = []
        box_targets = []
        mask_targets = []

        for output, target in zip(outputs, targets):
            scores = output["scores"]
            labels = output["labels"]

            # Keep detections above the score threshold.
            keep = scores >= SCORE_THRESHOLD

            boxes = output["boxes"][keep].cpu()
            kept_scores = scores[keep].cpu()
            kept_labels = labels[keep].cpu()

            masks = output["masks"][keep].squeeze(1)
            masks = (masks >= 0.5).cpu()

            box_predictions.append({
                "boxes": boxes,
                "scores": kept_scores,
                "labels": kept_labels,
            })

            mask_predictions.append({
                "masks": masks,
                "scores": kept_scores,
                "labels": kept_labels,
            })

            gt_boxes = target["boxes"]
            gt_labels = target["labels"]
            gt_masks = target["masks"].bool()

            box_targets.append({
                "boxes": gt_boxes,
                "labels": gt_labels,
            })

            mask_targets.append({
                "masks": gt_masks,
                "labels": gt_labels,
            })

            # Select the highest-scoring pet detection.
            pet_indices = torch.where(
                (output["labels"] == 1)
                & (output["scores"] >= SCORE_THRESHOLD)
            )[0]

            if len(pet_indices) > 0:
                best_index = pet_indices[
                    torch.argmax(output["scores"][pet_indices])
                ]
                predicted_mask = (
                    output["masks"][best_index, 0] >= 0.5
                ).cpu().numpy().astype(np.uint8)
            else:
                predicted_mask = np.zeros(
                    (256, 256), dtype=np.uint8
                )

            ground_truth_mask = (
                target["masks"][0].numpy().astype(np.uint8)
            )

            intersection = np.logical_and(
                predicted_mask, ground_truth_mask
            ).sum()

            union = np.logical_or(
                predicted_mask, ground_truth_mask
            ).sum()

            iou = intersection / union if union > 0 else 0.0

            image_id = int(target["image_id"].item())

            image_ids.append(image_id)
            predicted_masks.append(predicted_mask)

            image_iou_results.append({
                "image_id": image_id,
                "pet_iou": float(iou),
            })

        box_metric.update(box_predictions, box_targets)
        mask_metric.update(mask_predictions, mask_targets)

        if batch_index % 50 == 0:
            print(
                f"Processed {batch_index}/{len(test_loader)} batches"
            )

    box_results = box_metric.compute()
    mask_results = mask_metric.compute()

    print("\nFINAL TEST RESULTS")
    print("-" * 60)
    print(f"Test images: {len(test_dataset)}")
    print(f"Box AP@0.5: {box_results['map_50'].item():.4f}")
    print(f"Box AP@0.5:0.95: {box_results['map'].item():.4f}")
    print(f"Mask AP@0.5: {mask_results['map_50'].item():.4f}")
    print(f"Mask AP@0.5:0.95: {mask_results['map'].item():.4f}")

    # Save overall test metrics.
    metrics_path = RESULTS_DIR / "test_metrics.csv"

    with open(metrics_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["metric", "value"])
        writer.writerow(["box_AP_50", box_results["map_50"].item()])
        writer.writerow(["box_AP_50_95", box_results["map"].item()])
        writer.writerow(["mask_AP_50", mask_results["map_50"].item()])
        writer.writerow(["mask_AP_50_95", mask_results["map"].item()])

    # Save per-image pet IoU for comparison with semantic segmentation.
    iou_path = RESULTS_DIR / "test_per_image_iou.csv"

    with open(iou_path, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["image_id", "pet_iou"],
        )
        writer.writeheader()
        writer.writerows(image_iou_results)

    # Save predicted masks so they can be compared with U-Net later.
    masks_path = RESULTS_DIR / "test_predicted_masks.npz"

    np.savez_compressed(
        masks_path,
        image_ids=np.asarray(image_ids, dtype=np.int64),
        pred_masks=np.asarray(predicted_masks, dtype=np.uint8),
    )

    print("\nSaved:")
    print(metrics_path)
    print(iou_path)
    print(masks_path)


if __name__ == "__main__":
    main()
