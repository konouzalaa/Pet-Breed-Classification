
import argparse
import cv2
import numpy as np

from src.experiments.load_experiment_config import load_final_config
from src.features.handcrafted_features import extract_handcrafted_features

from src.preprocessing.filters import (
    mean_filter,
    gaussian_filter,
    median_filter
)
from src.preprocessing.contrast import (
    histogram_equalization,
    contrast_stretching
)
from src.preprocessing.normalization import intensity_normalization
from src.preprocessing.resizing import resize_image


def preprocess_image(image, config):

    # Filtering
    filtering = config["filtering"]

    if filtering == "mean":
        image = mean_filter(image)
    elif filtering == "gaussian":
        image = gaussian_filter(image)
    elif filtering == "median":
        image = median_filter(image)
    elif filtering != "none":
        raise ValueError(f"Unsupported filtering option: {filtering}")

    # Contrast enhancement
    contrast = config["contrast"]

    if contrast == "histogram_equalization":
        image = histogram_equalization(image)
    elif contrast == "contrast_stretching":
        image = contrast_stretching(image)
    elif contrast != "none":
        raise ValueError(f"Unsupported contrast option: {contrast}")

    # Intensity normalization
    if config["normalization"]:
        image = intensity_normalization(image)

    # Resizing
    resolution = tuple(config["resolution"])
    image = resize_image(image, resolution)

    return image


def test_feature_pipeline(image_path, config=None):

    if config is None:
        config = load_final_config()

    preprocessing_config = config["preprocessing"]

    descriptor_config = {
        **config["descriptors"],
        "hog_type": config["hog_type"]
    }

    # Load image
    image = cv2.imread(image_path)

    assert image is not None, f"Could not load image: {image_path}"

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Preprocessing
    processed_image = preprocess_image(image, preprocessing_config)
    # Feature extraction
    features = extract_handcrafted_features(processed_image,descriptor_config)

    feature_vector = features["all"]

    # Results
    print("\nPipeline configuration:")
    print(config)

    print("\nImage:", image_path)
    print("Original image shape:", image.shape)
    print("Processed image shape:", processed_image.shape)
    print("Feature vector shape:", feature_vector.shape)
    print("Feature count:", len(feature_vector))
    print("Feature vector dtype:", feature_vector.dtype)

    # Validation
    expected_resolution = tuple(preprocessing_config["resolution"])

    assert processed_image.shape[:2] == expected_resolution
    assert feature_vector.ndim == 1
    assert len(feature_vector) > 0
    assert np.isfinite(feature_vector).all()

    print("\nFeature extraction pipeline test passed.")

    return feature_vector


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Test the JSON-configured handcrafted feature pipeline."
    )

    parser.add_argument(
        "--image",
        type=str,
        default="data/raw/oxford_iiit_pet/images/Abyssinian_1.jpg",
        help="Path to the input image."
    )

    args = parser.parse_args()

    test_feature_pipeline(args.image)
