import numpy as np
from src.data.load_dataset import load_split
from src.features.glcm import (calculate_glcm, calculate_glcm_statistics, glcm_features)

X_train, y_train, train_images = load_split("train")
image = train_images[0]
glcm = calculate_glcm(image, distance=1,angle=0,levels=16)

print("GLCM shape:", glcm.shape)
print("GLCM minimum:", glcm.min())
print("GLCM maximum:", glcm.max())
print("GLCM sum:", glcm.sum())

statistics = calculate_glcm_statistics(glcm)
print("\nGLCM statistics:")
print("Contrast:", statistics[0])
print("Homogeneity:", statistics[1])
print("Energy:", statistics[2])
print("Correlation:", statistics[3])
print("Entropy:", statistics[4])

features = glcm_features(image)# Test the complete descriptor
print("\nFeature vector shape:", features.shape)
print("Feature count:", len(features))
print("Feature values:", features)


import matplotlib.pyplot as plt
import seaborn as sns

# Visualize GLCM as a heatmap
plt.figure(figsize=(12, 8))

sns.heatmap(
    glcm,
    annot=True,
    fmt=".2f",
    cmap="Blues",
    xticklabels=range(16),
    yticklabels=range(16),
    square=True,
    cbar=True
)

plt.title("Gray-Level Co-occurrence Matrix (GLCM)")
plt.xlabel("Gray Level j")
plt.ylabel("Gray Level i")
plt.tight_layout()
plt.show()