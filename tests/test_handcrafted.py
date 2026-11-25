import cv2

from src.data.load_dataset import load_split
from src.features.handcrafted_features import extract_handcrafted_features

X_train, y_train, train_images = load_split("train")
image = train_images[0]

image = cv2.resize(image, (64, 64)) # Resize to 64 x 64

# Test standard HOG
features = extract_handcrafted_features(image, hog_type="standard")
print("STANDARD HOG")
for name, vector in features.items():
    print(f"{name}: {vector.shape}")

# Test pooled HOG
pooled_features = extract_handcrafted_features(image, hog_type="pooled")
print("\nPOOLED HOG")
for name, vector in pooled_features.items():
    print(f"{name}: {vector.shape}")
