import cv2
import numpy as np

from src.data.load_dataset import load_split
from src.features.colour_features import (
    calculate_statistics,
    calculate_colour_histograms,
    colour_features
)

X_train, y_train, train_images = load_split("train")

image = train_images[0]

statistics = calculate_statistics(image)
histograms = calculate_colour_histograms(image)
features = colour_features(image)

print("Statistics count:", len(statistics))
print("Histogram count:", len(histograms))
print("Total feature count:", len(features))

print("\nHistogram sums:")

for i in range(4):
    histogram = histograms[i * 16:(i + 1) * 16]
    print(f"Histogram {i + 1} sum:", np.sum(histogram))

print("\nFeature vector shape:", features.shape)