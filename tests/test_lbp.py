import matplotlib.pyplot as plt
import numpy as np
from src.data.load_dataset import load_split
from src.features.lbp import calculate_lbp
from src.features.lbp import (
    calculate_uniform_lbp,
    lbp_features
)

X_train, y_train, train_images = load_split("train")

image = train_images[500]

lbp_image = calculate_lbp(image)
uniform_image = calculate_uniform_lbp(image)
features = lbp_features(image)


print("Uniform LBP shape:", uniform_image.shape)
print("Minimum label:", uniform_image.min())
print("Maximum label:", uniform_image.max())

print("LBP feature count:", len(features))
print("Feature vector shape:", features.shape)

print("Full histogram sum:", np.sum(features[:59]))
print("First grid histogram sum:", np.sum(features[59:118]))
print("Original image shape:", image.shape)
print("LBP image shape:", lbp_image.shape)
print("Minimum LBP code:", lbp_image.min())
print("Maximum LBP code:", lbp_image.max())

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(image)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(uniform_image, cmap="gray")
plt.title("Uniform LBP Image")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(lbp_image, cmap="gray")
plt.title("LBP Image")
plt.axis("off")

plt.show()