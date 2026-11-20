
import matplotlib
import numpy as np
import matplotlib.pyplot as plt
import cv2

print(matplotlib.get_backend())

from src.data.load_dataset import load_split
from src.preprocessing.filters import mean_filter, gaussian_filter, median_filter
from src.preprocessing.normalization import intensity_normalization
from src.preprocessing.contrast import histogram_equalization, calculate_histogram


# 1. Load dataset
X_train, y_train, train_images = load_split('train')

image = train_images[2]  # Select one training image


# 2. Filtering
mean_result = mean_filter(image, 3)
gaussian_result = gaussian_filter(image)
median_result = median_filter(image, 3)

print("\n--- Filtering ---")
print("Original shape:", image.shape)
print("Mean filter shape:", mean_result.shape)
print("Gaussian filter shape:", gaussian_result.shape)
print("Median filter shape:", median_result.shape)

print("Mean changed pixels:", np.any(image != mean_result))
print("Gaussian changed pixels:", np.any(image != gaussian_result))
print("Median changed pixels:", np.any(image != median_result))


# 3. Intensity normalization
normalized_result = intensity_normalization(image)

print("\n--- Intensity Normalization ---")
print("Original shape:", image.shape)
print("Normalized shape:", normalized_result.shape)

print("Original minimum:", np.min(image))
print("Original maximum:", np.max(image))
print("Normalized minimum:", np.min(normalized_result))
print("Normalized maximum:", np.max(normalized_result))


# 4. Histogram equalization
equalized_image = histogram_equalization(image)

print("\n--- Histogram Equalization ---")
print("Original shape:", image.shape)
print("Equalized shape:", equalized_image.shape)

# Extract V channels from original and equalized images
original_hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
equalized_hsv = cv2.cvtColor(equalized_image, cv2.COLOR_RGB2HSV)

original_hist = calculate_histogram(original_hsv[:, :, 2])
equalized_hist = calculate_histogram(equalized_hsv[:, :, 2])

print("Original histogram total:", np.sum(original_hist))
print("Equalized histogram total:", np.sum(equalized_hist))
print("Histograms changed:", np.any(original_hist != equalized_hist))


# 5. Display results
plt.figure(figsize=(12, 8))

plt.subplot(2, 3, 1)
plt.imshow(image)
plt.title("Original Image")
plt.axis("off")

plt.subplot(2, 3, 2)
plt.imshow(mean_result)
plt.title("Mean Filter")
plt.axis("off")

plt.subplot(2, 3, 3)
plt.imshow(gaussian_result)
plt.title("Gaussian Filter")
plt.axis("off")

plt.subplot(2, 3, 4)
plt.imshow(median_result)
plt.title("Median Filter")
plt.axis("off")

plt.subplot(2, 3, 5)
plt.imshow(normalized_result)
plt.title("Intensity Normalization")
plt.axis("off")

plt.subplot(2, 3, 6)
plt.imshow(equalized_image)
plt.title("Histogram Equalization")
plt.axis("off")

plt.tight_layout()
plt.show()
