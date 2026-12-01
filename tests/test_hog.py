import cv2

from src.data.load_dataset import load_split
from src.features.hog import (calculate_gradients, calculate_cell_histograms, hog_features, pooled_hog_features)

X_train, y_train, train_images = load_split("train")
image = train_images[0]

# Resize to 64 x 64 for this test
image = cv2.resize(image, (64, 64))

magnitude, orientation = calculate_gradients(image) # Test gradient calculation

print("--- Gradients ---")
print("Magnitude shape:", magnitude.shape)
print("Orientation shape:", orientation.shape)
print("Minimum magnitude:", magnitude.min())
print("Maximum magnitude:", magnitude.max())
print("Minimum orientation:", orientation.min())
print("Maximum orientation:", orientation.max())


# Test cell histograms
histograms = calculate_cell_histograms(magnitude, orientation, cell_size=8, bins=9)
print("\n--- Cell Histograms ---")
print("Histogram shape:", histograms.shape)


# Test standard HOG
features = hog_features(image)

print("\n--- Standard HOG ---")
print("Feature vector shape:", features.shape)
print("Feature count:", len(features))


# Test pooled HOG
pooled_features = pooled_hog_features(image)

print("\n--- Pooled HOG ---")
print("Feature vector shape:", pooled_features.shape)
print("Feature count:", len(pooled_features))
#print("Feature values:", pooled_features)

import matplotlib.pyplot as plt

# Visualize original image and pooled HOG features
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Original image
axes[0].imshow(image)
axes[0].set_title("Original Image (64x64)")
axes[0].axis("off")

# Pooled HOG features
axes[1].bar(
    range(len(pooled_features)),
    pooled_features,
    width=0.8
)
axes[1].set_title("Pooled HOG Features")
axes[1].set_xlabel("Feature Index")
axes[1].set_ylabel("Feature Value")
axes[1].grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.show()