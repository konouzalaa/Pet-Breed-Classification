
from pathlib import Path
import argparse

import torch
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image
from torchvision.transforms import functional as TF


from src.instance_segmentation.model import build_model


ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT_PATH = (
    ROOT / "results" / "instance_segmentation" / "maskrcnn_best_pet_only.pth"
)

IMAGE_SIZE = (256, 256)

CLASS_NAMES = {
    1: "Pet",
}

MASK_THRESHOLD = 0.5
DEFAULT_CONFIDENCE_THRESHOLD = 0.5


def load_model(device):
    """Load the trained Mask R-CNN model."""

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    model = build_model(pretrained=False)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    model.to(device)
    model.eval()

    print("\nModel loaded successfully.")
    print("Architecture: Mask R-CNN ResNet-50 FPN")
    print("Input resolution:", IMAGE_SIZE)
    print("Classes: Background (0), Pet (1)")
    print("Learning rate:", checkpoint["learning_rate"])
    print("Best epoch:", checkpoint["best_epoch"])
    print("Best validation mask AP:", checkpoint["best_mask_map"])

    return model


@torch.no_grad()
def predict(
    model,
    image_path,
    device,
    confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
):
    """Predict on a resized image and map predictions to original dimensions."""

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    # Preserve original image.
    original_image = Image.open(image_path).convert("RGB")

    original_width, original_height = original_image.size

    # Resize image for model inference.
    resized_image = original_image.resize(
        IMAGE_SIZE,
        Image.Resampling.BILINEAR,
    )

    image_tensor = TF.to_tensor(resized_image).to(device)

    # Run inference.
    output = model([image_tensor])[0]

    # Filter predictions by confidence.
    keep = output["scores"] >= confidence_threshold

    boxes = output["boxes"][keep].cpu().numpy()
    labels = output["labels"][keep].cpu().numpy()
    scores = output["scores"][keep].cpu().numpy()

    masks = output["masks"][keep, 0].cpu().numpy()

    # Convert predicted masks to binary masks.
    masks = masks >= MASK_THRESHOLD

    # Scale bounding boxes back to original image dimensions.
    scale_x = original_width / IMAGE_SIZE[0]
    scale_y = original_height / IMAGE_SIZE[1]

    boxes[:, [0, 2]] *= scale_x
    boxes[:, [1, 3]] *= scale_y

    # Resize each predicted mask to original dimensions.
    original_masks = []

    for mask in masks:

        mask_image = Image.fromarray(
            mask.astype(np.uint8) * 255
        )

        mask_image = mask_image.resize(
            (original_width, original_height),
            Image.Resampling.NEAREST,
        )

        original_mask = np.array(mask_image) >= 128

        original_masks.append(original_mask)

    if original_masks:
        masks = np.stack(original_masks)
    else:
        masks = np.empty(
            (0, original_height, original_width),
            dtype=bool,
        )

    return original_image, boxes, labels, scores, masks


def visualize_predictions(
    image,
    boxes,
    labels,
    scores,
    masks,
    save_path=None,
):
    """Visualize predictions on the original image."""

    image_array = np.array(image)

    fig, ax = plt.subplots(figsize=(12, 10))
    ax.imshow(image_array)

    # Display segmentation masks.
    for mask in masks:

        overlay = np.zeros(
            (*mask.shape, 4),
            dtype=np.float32,
        )

        overlay[mask] = [0.1, 0.8, 0.2, 0.4]

        ax.imshow(overlay)

    # Display bounding boxes and labels.
    for box, label, score in zip(boxes, labels, scores):

        x1, y1, x2, y2 = box

        rectangle = patches.Rectangle(
            (x1, y1),
            x2 - x1,
            y2 - y1,
            linewidth=2,
            edgecolor="red",
            facecolor="none",
        )

        ax.add_patch(rectangle)

        class_name = CLASS_NAMES.get(
            int(label),
            f"Class {label}",
        )

        ax.text(
            x1,
            max(y1 - 8, 0),
            f"{class_name}: {score:.3f}",
            color="white",
            fontsize=11,
            bbox={
                "facecolor": "red",
                "alpha": 0.8,
            },
        )

    ax.set_title(
        f"Mask R-CNN | Detected instances: {len(boxes)}"
    )

    ax.axis("off")
    plt.tight_layout()

    if save_path is not None:

        save_path = Path(save_path)
        save_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        plt.savefig(
            save_path,
            dpi=200,
            bbox_inches="tight",
        )

        print("\nVisualization saved:", save_path)

    plt.show()
    plt.close(fig)


def main():

    parser = argparse.ArgumentParser(
        description="Oxford-IIIT Pet Instance Segmentation"
    )

    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Input image path",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_CONFIDENCE_THRESHOLD,
        help="Minimum detection confidence",
    )

    parser.add_argument(
        "--save",
        type=str,
        default=None,
        help="Optional visualization output path",
    )

    args = parser.parse_args()

    if not 0 <= args.threshold <= 1:
        parser.error("Threshold must be between 0 and 1.")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 60)
    print("PET INSTANCE SEGMENTATION")
    print("=" * 60)

    print("Device:", device)
    print("Input image:", args.image)
    print("Model input size:", IMAGE_SIZE)
    print("Confidence threshold:", args.threshold)

    model = load_model(device)

    image, boxes, labels, scores, masks = predict(
        model=model,
        image_path=args.image,
        device=device,
        confidence_threshold=args.threshold,
    )

    print("\nPrediction Results")
    print("=" * 60)

    if len(boxes) == 0:
        print("No pets detected.")

    for index, (box, label, score, mask) in enumerate(
        zip(boxes, labels, scores, masks),
        start=1,
    ):

        print(f"\nInstance {index}")
        print("Class:", CLASS_NAMES.get(int(label), "Unknown"))
        print(f"Confidence: {score:.4f}")
        print("Bounding box:", box.tolist())
        print("Mask area:", int(mask.sum()), "pixels")

    print("\nOriginal image size:", image.size)
    print("Total detected instances:", len(boxes))

    visualize_predictions(
        image=image,
        boxes=boxes,
        labels=labels,
        scores=scores,
        masks=masks,
        save_path=args.save,
    )


if __name__ == "__main__":
    main()
