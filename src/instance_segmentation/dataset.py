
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


class PetInstanceDataset(Dataset):

    def __init__(self, split="train"):

        if split not in ("train", "val", "test"):
            raise ValueError("split must be train, val, or test")

        self.split = split
        self.training = split == "train"

        split_file = SPLIT_DIR / f"{split}.txt"

        if not split_file.exists():
            raise FileNotFoundError(split_file)

        self.samples = []
        invalid_samples = []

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
                raise FileNotFoundError(image_path)

            if not mask_path.exists():
                raise FileNotFoundError(mask_path)

            trimap = np.array(
                Image.open(mask_path),
                dtype=np.uint8
            )

            if not np.isin(trimap, [1, 2, 3]).all():
                raise ValueError(
                    f"Unexpected trimap values: {stem}"
                )

            if not np.any(trimap != 2):
                invalid_samples.append(stem)
                continue

            self.samples.append((image_path, mask_path))

        print(
            f"Loaded {len(self.samples)}/{len(entries)} "
            f"{split} samples. "
            f"Excluded {len(invalid_samples)} empty annotations."
        )

        if invalid_samples:
            print("Excluded:", ", ".join(invalid_samples))

        print(
            f"Loaded {len(self.samples)} {split} instance samples."
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        image_path, mask_path = self.samples[index]

        image = Image.open(image_path).convert("RGB")
        trimap = Image.open(mask_path)

        # Apply identical horizontal flip to image and trimap.
        if self.training and random.random() < 0.5:
            image = ImageOps.mirror(image)
            trimap = ImageOps.mirror(trimap)

        # Resize image smoothly.
        image = image.resize(
            (IMAGE_SIZE[1], IMAGE_SIZE[0]),
            Image.Resampling.BILINEAR
        )

        # Preserve discrete annotation values.
        trimap = trimap.resize(
            (IMAGE_SIZE[1], IMAGE_SIZE[0]),
            Image.Resampling.NEAREST
        )

        # Convert RGB image to tensor in [0, 1].
        # Do NOT ImageNet-normalize here:
        # Mask R-CNN performs its own normalization.
        image = TF.to_tensor(image)

        trimap = np.array(trimap, dtype=np.uint8)

        # Validate original Oxford-IIIT Pet labels.
        if not np.isin(trimap, [1, 2, 3]).all():
            raise ValueError(
                f"Unexpected trimap values: {np.unique(trimap)}"
            )

        # Pet = original values 1 and 3.
        # Background = original value 2.
        # print(
        #     f"\nImage: {image_path.name}"
        #     f"\nOriginal annotation values: "
        #     f"{np.unique(trimap, return_counts=True)}"
        # )
        pet_mask = (trimap != 2).astype(np.uint8)

        mask = torch.from_numpy(pet_mask)

        # Calculate bounding box from foreground pixels.
        y_coordinates, x_coordinates = np.where(pet_mask == 1)

        if len(x_coordinates) == 0:
            raise ValueError(
                f"Empty pet mask: {image_path.name}"
            )

        x_min = x_coordinates.min()
        y_min = y_coordinates.min()
        x_max = x_coordinates.max() + 1
        y_max = y_coordinates.max() + 1

        boxes = torch.tensor(
            [[x_min, y_min, x_max, y_max]],
            dtype=torch.float32
        )

        # One foreground class: pet.
        labels = torch.tensor([1], dtype=torch.int64)

        # Mask R-CNN expects [N, H, W].
        masks = mask.unsqueeze(0)

        
        area = torch.tensor(
    [float(pet_mask.sum())],
    dtype=torch.float32
        )

        iscrowd = torch.zeros(1, dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels,
            "masks": masks,
            "image_id": torch.tensor([index]),
            "area": area,
            "iscrowd": iscrowd
        }

        return image, target
