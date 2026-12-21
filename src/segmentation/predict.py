
import argparse
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

from PIL import Image
from torchvision.transforms import functional as TF

from src.segmentation.model import build_segmentation_model
from src.segmentation.dataset import IMAGE_SIZE


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NUM_CLASSES = 3

CLASS_NAMES = ["Pet", "Background", "Border"]

# RGB colors for visualization
COLORS = np.array([
    [255, 80, 80],    # Pet
    [50, 180, 80],    # Background
    [255, 220, 50],   # Border
], dtype=np.uint8)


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

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Loaded checkpoint:", checkpoint_path)
    print("Best epoch:", checkpoint["epoch"])
    print("Validation mIoU:", checkpoint["val_mean_iou"])

    return model


def preprocess_image(image_path):

    # Load original RGB image
    image = Image.open(image_path).convert("RGB")

    # Keep original dimensions for visualization
    original_image = np.array(image)

    # Resize exactly as in training
    image = image.resize(
        (IMAGE_SIZE[1], IMAGE_SIZE[0]),
        Image.Resampling.BILINEAR
    )

    # Convert to tensor
    image_tensor = TF.to_tensor(image)

    # Apply the same ImageNet normalization
    image_tensor = TF.normalize(
        image_tensor,
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

    return original_image, image_tensor


def predict(model, image_tensor):

    image_tensor = image_tensor.unsqueeze(0).to(DEVICE)

    with torch.inference_mode():

        outputs = model(image_tensor)

        prediction = outputs.argmax(dim=1)[0]

    return prediction.cpu().numpy()


def visualize(original_image, prediction):

    # Resize prediction back to original image dimensions
    prediction_image = Image.fromarray(
        prediction.astype(np.uint8)
    )

    prediction_image = prediction_image.resize(
        (original_image.shape[1], original_image.shape[0]),
        Image.Resampling.NEAREST
    )

    prediction = np.array(prediction_image)

    # Convert class IDs to RGB colors
    colored_mask = COLORS[prediction]

    # Blend segmentation with original image
    overlay = (
        0.55 * original_image.astype(np.float32)
        + 0.45 * colored_mask.astype(np.float32)
    ).clip(0, 255).astype(np.uint8)

    # Visualization
    fig, axes = plt.subplots(1, 3, figsize=(18, 7))

    axes[0].imshow(original_image)
    axes[0].set_title("Original Image")

    axes[1].imshow(colored_mask)
    axes[1].set_title("Predicted Segmentation")

    axes[2].imshow(overlay)
    axes[2].set_title("Segmentation Overlay")

    for ax in axes:
        ax.axis("off")

    # Class legend
    from matplotlib.patches import Patch

    legend = [
        Patch(facecolor=COLORS[i] / 255, label=CLASS_NAMES[i])
        for i in range(NUM_CLASSES)
    ]

    fig.legend(
        handles=legend,
        loc="lower center",
        ncol=3,
        frameon=False
    )

    plt.tight_layout(rect=[0, 0.08, 1, 1])
    plt.show()


def main():

    parser = argparse.ArgumentParser(
        description="Pet segmentation inference"
    )

    parser.add_argument("--image", required=True)
    parser.add_argument("--checkpoint", required=True)

    args = parser.parse_args()

    image_path = Path(args.image)
    checkpoint_path = Path(args.checkpoint)

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    # Load model
    model = load_model(checkpoint_path)

    # Preprocess image
    original_image, image_tensor = preprocess_image(image_path)

    # Generate prediction
    prediction = predict(model, image_tensor)

    # Display results
    visualize(original_image, prediction)


if __name__ == "__main__":
    main()
