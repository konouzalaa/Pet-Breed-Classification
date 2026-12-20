
from pathlib import Path
import random

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF


# Project paths
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "raw" / "oxford_iiit_pet"
IMAGE_DIR = DATA_DIR / "images"
MASK_DIR = DATA_DIR / "annotations" / "trimaps"
SPLIT_DIR = ROOT / "data" / "splits"

IMAGE_SIZE = (256, 256)

# Original trimap values:
# 1 = pet, 2 = background, 3 = border
# Training labels:
# 0 = pet, 1 = background, 2 = border
MASK_MAPPING = {
    1: 0,
    2: 1,
    3: 2,
}


class PetSegmentationDataset(Dataset):

    def __init__(self, split="train"):
        if split not in ("train", "val", "test"):
            raise ValueError("split must be train, val, or test")

        self.split = split
        self.training = split == "train"

        split_file = SPLIT_DIR / f"{split}.txt"

        if not split_file.exists():
            raise FileNotFoundError(f"Split file not found: {split_file}")

        if not IMAGE_DIR.exists():
            raise FileNotFoundError(f"Image directory not found: {IMAGE_DIR}")

        if not MASK_DIR.exists():
            raise FileNotFoundError(f"Trimap directory not found: {MASK_DIR}")

        self.samples = []

        with open(split_file, "r") as file:
            entries = [
                line.strip().split()[0]
                for line in file
                if line.strip()
            ]

        for entry in entries:
            stem = Path(entry).stem

            image_path = IMAGE_DIR / f"{stem}.jpg"
            mask_path = MASK_DIR / f"{stem}.png"

            if not image_path.exists():
                raise FileNotFoundError(
                    f"Image missing for {stem}: {image_path}"
                )

            if not mask_path.exists():
                raise FileNotFoundError(
                    f"Trimap missing for {stem}: {mask_path}"
                )

            self.samples.append((image_path, mask_path))

        print(
            f"Loaded {len(self.samples)} {split} segmentation samples."
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, mask_path = self.samples[index]

        # Load RGB image and original trimap values.
        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path)

        # Apply the same horizontal flip to image and mask.
        if self.training and random.random() < 0.5:
            image = ImageOps.mirror(image)
            mask = ImageOps.mirror(mask)

        # Resize image smoothly, but preserve discrete mask labels.
        image = image.resize(
            (IMAGE_SIZE[1], IMAGE_SIZE[0]),
            Image.Resampling.BILINEAR
        )

        mask = mask.resize(
            (IMAGE_SIZE[1], IMAGE_SIZE[0]),
            Image.Resampling.NEAREST
        )

        # Convert image to tensor and apply ImageNet normalization.
        image = TF.to_tensor(image)

        image = TF.normalize(
            image,
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

        # Convert mask to integer class IDs.
        mask = np.array(mask, dtype=np.uint8)

        unique_values = np.unique(mask)
        if not np.isin(unique_values, [1, 2, 3]).all():
            raise ValueError(
                f"Unexpected trimap values in {mask_path}: "
                f"{unique_values}"
            )

        mapped_mask = np.zeros_like(mask, dtype=np.int64)

        for original_value, class_id in MASK_MAPPING.items():
            mapped_mask[mask == original_value] = class_id

        mask = torch.from_numpy(mapped_mask)

        return image, mask
