
from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


DATASET_DIR = Path("data/raw/oxford_iiit_pet")
IMAGE_DIR = DATASET_DIR / "images"
SPLIT_DIR = Path("data/splits")


class PetDataset(Dataset):
    def __init__(self, split_name, transform=None):
        split_file = SPLIT_DIR / f"{split_name}.txt"
        self.data = pd.read_csv(
            split_file,
            sep=r"\s+",
            header=None
        )

        self.image_names = self.data.iloc[:, 0].tolist()

        # Original labels are 1–37; PyTorch requires 0–36.
        self.labels = (self.data.iloc[:, 1] - 1).tolist()

        self.transform = transform

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, index):
        image_path = IMAGE_DIR / f"{self.image_names[index]}.jpg"

        image = Image.open(image_path).convert("RGB")
        label = self.labels[index]

        if self.transform:
            image = self.transform(image)

        return image, label


# Identical preprocessing for all three classifiers.
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(
        brightness=0.1,
        contrast=0.1,
        saturation=0.1
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def get_datasets():
    train_dataset = PetDataset("train", train_transform)
    val_dataset = PetDataset("val", val_transform)

    return train_dataset, val_dataset
