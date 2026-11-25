import torch

from src.features.transformer import (load_transformer, preprocess_transformer_image,
 extract_transformer_features,
 extract_transformer_features_batch)
from src.data.load_dataset import load_split

X_train, y_train, train_images = load_split('train')

image = train_images[0]

model = load_transformer()

tensor = preprocess_transformer_image(image)

features = extract_transformer_features(image, model)

tensor1 = preprocess_transformer_image(train_images[0])
tensor2 = preprocess_transformer_image(train_images[1])
tensor3 = preprocess_transformer_image(train_images[2])

batch = torch.stack([tensor1, tensor2, tensor3])

features = extract_transformer_features_batch(train_images,model)

print("Training feature matrix shape:", features.shape)
print("Number of images:", features.shape[0])
print("Features per image:", features.shape[1])

#print("Batch extraction shape:", features.shape)

#print("Batch shape:", batch.shape)

#print("Feature vector shape:", features.shape)
#print("Feature count:", len(features))
#print("Feature sample:", features[:10])