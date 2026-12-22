import json
from pathlib import Path
import argparse

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torchvision.transforms as T

from PIL import Image, ImageDraw, ImageFont
from torchvision.transforms import InterpolationMode

from src.instance_segmentation.model import build_model
from src.models.classifiers import build_convnext_tiny


# --------------------------------------------------
# Paths and configuration
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]

SEGMENTATION_CHECKPOINT = (
    ROOT_DIR / "results/instance_segmentation/maskrcnn_best_pet_only.pth"
)

CLASSIFICATION_CHECKPOINT = (
    ROOT_DIR / "results/classification/convnext_tiny_tuned_best.pth"
)

CONFIG_PATH = (
    ROOT_DIR / "results/classification/convnext_tuning/best_config.json"
)

TRAIN_SPLIT = ROOT_DIR / "data/splits/train.txt"


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEGMENTATION_SIZE = 256
NUM_CLASSES = 37

SEGMENTATION_THRESHOLD = 0.5


# --------------------------------------------------
# Class mapping
# --------------------------------------------------

def load_class_names():
    """
    Reconstruct the zero-indexed class mapping from train.txt.

    Original labels are 1-37.
    Model labels are 0-36.
    """

    data = pd.read_csv(
        TRAIN_SPLIT,
        sep=r"\s+",
        header=None
    )

    class_names = {}

    for _, row in data.iterrows():
        image_name = row.iloc[0]
        label = int(row.iloc[1]) - 1

        # Remove the final image number, preserving breed underscores.
        breed_name = image_name.rsplit("_", 1)[0]

        if label in class_names and class_names[label] != breed_name:
            raise ValueError(
                f"Inconsistent breed mapping for class {label}"
            )

        class_names[label] = breed_name

    if len(class_names) != NUM_CLASSES:
        raise ValueError(
            f"Expected {NUM_CLASSES} classes, "
            f"but found {len(class_names)}."
        )

    return [class_names[i] for i in range(NUM_CLASSES)]


# --------------------------------------------------
# Classification preprocessing
# --------------------------------------------------

classifier_transform = T.Compose([
    T.Resize(
        (224, 224),
        interpolation=InterpolationMode.BILINEAR
    ),
    T.ToTensor(),
    T.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# --------------------------------------------------
# Load models
# --------------------------------------------------

def load_models():
    # Read the selected best configuration.
    with open(CONFIG_PATH, "r") as f:
        best_config = json.load(f)

    print("Using best ConvNeXt configuration:")
    print(json.dumps(best_config, indent=4))

    # Segmentation model.
    segmentation_model = build_model(pretrained=False)

    segmentation_checkpoint = torch.load(
        SEGMENTATION_CHECKPOINT,
        map_location=DEVICE,
        weights_only=False
    )

    segmentation_model.load_state_dict(
        segmentation_checkpoint["model_state_dict"]
    )

    segmentation_model.to(DEVICE)
    segmentation_model.eval()

    # Classification model.
    classification_model = build_convnext_tiny(
        num_classes=NUM_CLASSES,
        pretrained=False
    )

    classification_state = torch.load(
        CLASSIFICATION_CHECKPOINT,
        map_location=DEVICE,
        weights_only=True
    )

    classification_model.load_state_dict(classification_state)

    classification_model.to(DEVICE)
    classification_model.eval()

    return segmentation_model, classification_model


# --------------------------------------------------
# Segmentation
# --------------------------------------------------

def segment_pet(image, model):
    """
    Run Mask R-CNN on a 256x256 image.

    Returns:
        original-resolution bounding box
        original-resolution binary mask
        detection confidence
    """

    original_width, original_height = image.size

    resized_image = image.resize(
        (SEGMENTATION_SIZE, SEGMENTATION_SIZE),
        Image.Resampling.BILINEAR
    )

    image_tensor = T.ToTensor()(resized_image).to(DEVICE)

    with torch.no_grad():
        prediction = model([image_tensor])[0]

    scores = prediction["scores"]
    labels = prediction["labels"]

    valid_indices = torch.where(
        (scores >= SEGMENTATION_THRESHOLD) & (labels == 1)
    )[0]

    if len(valid_indices) == 0:
        return None

    # Select the highest-confidence pet detection.
    best_index = valid_indices[
        torch.argmax(scores[valid_indices])
    ]

    score = scores[best_index].item()

    box = prediction["boxes"][best_index].detach().cpu().numpy()

    mask = prediction["masks"][best_index, 0].detach().cpu().numpy()

    # Scale bounding box back to original image dimensions.
    scale_x = original_width / SEGMENTATION_SIZE
    scale_y = original_height / SEGMENTATION_SIZE

    box[[0, 2]] *= scale_x
    box[[1, 3]] *= scale_y

    box = np.round(box).astype(int)

    # Resize the predicted mask to original resolution.
    binary_mask = (mask >= 0.5).astype(np.uint8)

    mask_image = Image.fromarray(binary_mask * 255)

    mask_image = mask_image.resize(
        (original_width, original_height),
        Image.Resampling.NEAREST
    )

    binary_mask = np.array(mask_image) > 127

    return box, binary_mask, score


# --------------------------------------------------
# Classification
# --------------------------------------------------

def classify_pet(image, mask, box, model, class_names):
    """
    Extract the segmented pet and predict its breed.
    """

    x1, y1, x2, y2 = box

    width, height = image.size

    # Clamp coordinates to image boundaries.
    x1 = max(0, min(x1, width))
    x2 = max(0, min(x2, width))
    y1 = max(0, min(y1, height))
    y2 = max(0, min(y2, height))

    if x2 <= x1 or y2 <= y1:
        raise ValueError("Invalid segmentation bounding box.")

    # Crop the original image and corresponding mask.
    image_crop = image.crop((x1, y1, x2, y2))
    mask_crop = mask[y1:y2, x1:x2]

    # Isolate the segmented pet.
    # White background is used outside the predicted mask.
    crop_array = np.array(image_crop).copy()

    crop_array[~mask_crop] = [255, 255, 255]

    segmented_crop = Image.fromarray(crop_array)

    # Apply the same validation preprocessing used during training.
    input_tensor = classifier_transform(segmented_crop)
    input_tensor = input_tensor.unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(input_tensor)

        probabilities = torch.softmax(logits, dim=1)

        confidence, predicted_class = torch.max(
            probabilities,
            dim=1
        )

    class_index = predicted_class.item()

    breed_name = class_names[class_index]
    confidence = confidence.item()

    return breed_name, confidence


# --------------------------------------------------
# Visualization
# --------------------------------------------------

def draw_prediction(image, box, mask, breed, confidence):
    image_array = np.array(image.convert("RGB"))

    fig, ax = plt.subplots(figsize=(10, 8))

    # Display original image.
    ax.imshow(image_array)

    # Green segmentation overlay.
    overlay = np.zeros((*mask.shape, 4))
    overlay[mask] = [0, 1, 0, 0.3]

    ax.imshow(overlay)

    # Bounding box.
    x1, y1, x2, y2 = box

    rect = plt.Rectangle(
        (x1, y1),
        x2 - x1,
        y2 - y1,
        linewidth=2,
        edgecolor="lime",
        facecolor="none"
    )

    ax.add_patch(rect)

    ax.set_title(
        f"{breed} ({confidence:.2%})",
        fontsize=14
    )

    ax.axis("off")
    plt.tight_layout()
    plt.show()

    return fig

# --------------------------------------------------
# Complete inference pipeline
# --------------------------------------------------

def predict(image_path, segmentation_model, classification_model, class_names):

    image = Image.open(image_path).convert("RGB")

    segmentation = segment_pet(image, segmentation_model)

    if segmentation is None:
        print("No pet detected.")
        return None

    box, mask, segmentation_confidence = segmentation

    breed, breed_confidence = classify_pet(
        image,
        mask,
        box,
        classification_model,
        class_names
    )

    result = draw_prediction(
        image,
        box,
        mask,
        breed,
        breed_confidence
    )

    print(f"Breed: {breed}")
    print(f"Classification confidence: {breed_confidence:.2%}")
    print(f"Segmentation confidence: {segmentation_confidence:.2%}")

    return draw_prediction(
        image,
        box,
        mask,
        breed,
        breed_confidence
    )


# --------------------------------------------------
# Main
# --------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Segment a pet and predict its breed."
    )

    parser.add_argument(
        "image",
        type=Path,
        help="Path to the input image."
    )

    args = parser.parse_args()

    if not args.image.is_file():
        parser.error(f"Image not found: {args.image}")

    segmentation_model, classification_model = load_models()
    class_names = load_class_names()

    result = predict(
        args.image,
        segmentation_model,
        classification_model,
        class_names
    )

