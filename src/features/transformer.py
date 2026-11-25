import torch
import timm
import numpy as np

from PIL import Image
from torchvision import transforms

def load_transformer():

    model = timm.create_model(
        "vit_base_patch16_224",
        pretrained=True,
        num_classes=0
    )

    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad = False

    return model


def preprocess_transformer_image(image):

    pil_image = Image.fromarray(image)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225)
        )
    ])

    tensor = transform(pil_image)

    return tensor

def extract_transformer_features(image, model):

    tensor = preprocess_transformer_image(image)
    tensor = tensor.unsqueeze(0)

    with torch.no_grad():
        features = model(tensor)

    features = features.squeeze(0)
    features = features.numpy()

    return features

def extract_transformer_features_batch(images, model, batch_size=32):

    all_features = []

    for i in range(0, len(images), batch_size):

        batch_images = images[i:i + batch_size]

        batch_tensors = [
            preprocess_transformer_image(image)
            for image in batch_images
        ]

        batch = torch.stack(batch_tensors)

        with torch.no_grad():
            features = model(batch)

        all_features.append(features.numpy())

    all_features = np.concatenate(all_features, axis=0)

    return all_features
