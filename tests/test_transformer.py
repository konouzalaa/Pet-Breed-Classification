import os
import numpy as np
import time
import psutil

from src.features.transformer import load_transformer, extract_transformer_features_batch
from src.data.load_dataset import load_split

os.makedirs("data/features", exist_ok=True)

# TRAIN
train_features_path = "data/features/vit_train.npy"
train_labels_path = "data/features/vit_train_labels.npy"
if os.path.exists(train_features_path) and os.path.exists(train_labels_path):

    print("Loading saved TRAIN features...")
    train_features = np.load(train_features_path)
    y_train = np.load(train_labels_path)

else:

    print("Extracting TRAIN features...")

    X_train, y_train, train_images = load_split('train')

    model = load_transformer()

    train_features = extract_transformer_features_batch(
        train_images, model
    )

    np.save(train_features_path, train_features)
    np.save(train_labels_path, y_train.to_numpy())

    print("TRAIN features and labels saved!")

print("TRAIN feature matrix shape:", train_features.shape)

# VAL
val_features_path = "data/features/vit_val.npy"
val_labels_path = "data/features/vit_val_labels.npy"

if os.path.exists(val_features_path) and os.path.exists(val_labels_path):

    print("Loading saved VAL features...")
    val_features = np.load(val_features_path)
    y_val = np.load(val_labels_path)

else:

    print("Extracting VAL features...")

    X_val, y_val, val_images = load_split('val')

    if 'model' not in locals():
        model = load_transformer()

    val_features = extract_transformer_features_batch(
        val_images, model
    )

    np.save(val_features_path, val_features)
    np.save(val_labels_path, y_val.to_numpy())

    print("VAL features and labels saved!")

print("VAL feature matrix shape:", val_features.shape)

# TEST
test_features_path = "data/features/vit_test.npy"
test_labels_path = "data/features/vit_test_labels.npy"

if os.path.exists(test_features_path) and os.path.exists(test_labels_path):

    print("Loading saved TEST features...")
    test_features = np.load(test_features_path)
    y_test = np.load(test_labels_path)

else:

    print("Extracting TEST features...")

    X_test, y_test, test_images = load_split('test')

    if 'model' not in locals():
        model = load_transformer()

    test_features = extract_transformer_features_batch(
        test_images, model
    )

    np.save(test_features_path, test_features)
    np.save(test_labels_path, y_test.to_numpy())

    print("TEST features and labels saved!")

print("TEST feature matrix shape:", test_features.shape)


print("\n--- ViT Feature Extraction Summary ---")
print("TRAIN:", train_features.shape)
print("VAL:  ", val_features.shape)
print("TEST: ", test_features.shape)
print("Features per image:", train_features.shape[1])

# MODEL INFO
model = load_transformer()

print("\n--- ViT Model Information ---")
print("Architecture:", model.pretrained_cfg.get("architecture"))
print("Model name:", model.pretrained_cfg.get("model_name"))
print("Pretrained configuration:", model.pretrained_cfg)


# EXTRACTION TIME AND MEMORY MEASUREMENT

print("\nLoading TRAIN images for measurement...")

X_train, y_train, train_images = load_split('train')

process = psutil.Process(os.getpid())

start_memory = process.memory_info().rss / (1024 ** 2)

start_time = time.time()

print("Starting ViT extraction...")

features = extract_transformer_features_batch(
    train_images,
    model
)

end_time = time.time()

end_memory = process.memory_info().rss / (1024 ** 2)

total_time = end_time - start_time
time_per_image = total_time / len(train_images)

print("\n ViT Extraction Time")
print("Total extraction time:", round(total_time, 2), "seconds")
print("Time per image:", round(time_per_image, 4), "seconds")

print("\n ViT Memory Usage ")
print("Memory before extraction:", round(start_memory, 2), "MB")
print("Memory after extraction:", round(end_memory, 2), "MB")
print("Memory difference:", round(end_memory - start_memory, 2), "MB")
