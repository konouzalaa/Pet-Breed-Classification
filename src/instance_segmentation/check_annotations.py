from pathlib import Path
import numpy as np
from PIL import Image

from src.instance_segmentation.dataset import (
    IMAGE_DIR,
    MASK_DIR,
    SPLIT_DIR,
)

for split in ["train", "val", "test"]:

    split_file = SPLIT_DIR / f"{split}.txt"

    invalid = []

    with open(split_file) as file:
        entries = [
            line.strip().split()[0]
            for line in file
            if line.strip()
        ]

    for entry in entries:
        stem = Path(entry).stem
        mask_path = MASK_DIR / f"{stem}.png"

        mask = np.array(
            Image.open(mask_path),
            dtype=np.uint8
        )

        foreground_pixels = np.count_nonzero(mask != 2)

        if foreground_pixels == 0:
            invalid.append(stem)

    print(f"\n{split.upper()}")
    print("Total samples:", len(entries))
    print("Invalid annotations:", len(invalid))

    for name in invalid:
        print("  ", name)