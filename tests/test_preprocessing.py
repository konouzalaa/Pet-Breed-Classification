import matplotlib
import numpy as np
import matplotlib.pyplot as plt
import cv2
print(matplotlib.get_backend())

# imports
from src.data.load_dataset import load_split
from src.preprocessing.filters import mean_filter, gaussian_filter, median_filter
from src.preprocessing.normalization import intensity_normalization
from src.preprocessing.contrast import histogram_equalization, calculate_histogram
from src.preprocessing.contrast import contrast_stretching
from src.features.colour_features import calculate_statistics
from src.features.colour_features import calculate_feature_histogram
from src.features.colour_features import calculate_colour_histograms
from src.features.colour_features import colour_features

# 1. Load dataset
X_train, y_train, train_images = load_split('train')

image = train_images[0]  # one training image 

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

# 5. Contrast Stretching
stretched_image = contrast_stretching(image)

print("Original shape:", image.shape)
print("Stretched shape:", stretched_image.shape)
print("Images changed:", not np.array_equal(image, stretched_image))

# Extract V channels from original and equalized images
original_hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
equalized_hsv = cv2.cvtColor(equalized_image, cv2.COLOR_RGB2HSV)

#Extract V channels from original and stretched images
stretched_hsv = cv2.cvtColor(stretched_image, cv2.COLOR_RGB2HSV)
stretched_v = stretched_hsv[:, :, 2]

original_hist = calculate_histogram(original_hsv[:, :, 2])
equalized_hist = calculate_histogram(equalized_hsv[:, :, 2])
stretched_hist = calculate_histogram(stretched_v)

print("Original histogram total:", np.sum(original_hist))
print("Equalized histogram total:", np.sum(equalized_hist))
print("Histograms changed:", np.any(original_hist != equalized_hist))

#extraaaaaaa remove later
features = calculate_statistics(train_images[0])
print(features)
print("Number of features:", len(features))

histogram = calculate_feature_histogram(train_images[0][:, :, 0], 16, (0, 256))
print(histogram)
print("Number of bins:", len(histogram))

histogram_features = calculate_colour_histograms(train_images[0])
print("Histogram features:", len(histogram_features))
print("Total histogram counts:", sum(histogram_features))

features = colour_features(train_images[0])
print("Colour descriptor:", features)
print("Number of features:", len(features))
print("Feature vector shape:", features.shape)

# 6. Display results
plt.figure(figsize=(16, 8))

plt.subplot(2, 4, 1)
plt.imshow(image)
plt.title("Original Image")
plt.axis("off")

plt.subplot(2, 4, 2)
plt.imshow(mean_result)
plt.title("Mean Filter")
plt.axis("off")

plt.subplot(2, 4, 3)
plt.imshow(gaussian_result)
plt.title("Gaussian Filter")
plt.axis("off")

plt.subplot(2, 4, 4)
plt.imshow(median_result)
plt.title("Median Filter")
plt.axis("off")

plt.subplot(2, 4, 5)
plt.imshow(normalized_result)
plt.title("Intensity Normalization")
plt.axis("off")

plt.subplot(2, 4, 6)
plt.imshow(equalized_image)
plt.title("Histogram Equalization")
plt.axis("off")

plt.subplot(2, 4, 7)
plt.imshow(stretched_image)
plt.title("Stretched Image")
plt.axis("off")

plt.tight_layout()

# 7. Display histograms
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.plot(original_hist)
plt.title("Original Histogram")
plt.xlabel("Intensity")
plt.ylabel("Frequency")

plt.subplot(1, 3, 2)
plt.plot(equalized_hist)
plt.title("Equalized Histogram")
plt.xlabel("Intensity")
plt.ylabel("Frequency")

plt.subplot(1, 3, 3)
plt.plot(stretched_hist)
plt.title("Stretched Histogram")
plt.xlabel("Intensity")
plt.ylabel("Frequency")

plt.tight_layout()
plt.subplots_adjust(wspace=0.4)

plt.show() 