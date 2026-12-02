"""
Times every pipeline stage on a small sample to find the bottleneck.
Run from the project root:  python profile_pipeline.py
Optional: N_SAMPLE=30 python profile_pipeline.py
"""
import os
import time
import cProfile
import pstats
import io

import numpy as np

from src.data.load_dataset import load_split
from src.preprocessing.filters import mean_filter, gaussian_filter, median_filter
from src.preprocessing.contrast import histogram_equalization, contrast_stretching
from src.preprocessing.normalization import intensity_normalization
from src.preprocessing.resizing import resize_image
from src.features.handcrafted_features import extract_handcrafted_features

N = int(os.environ.get("N_SAMPLE", 20))
KERNEL_SIZE = 3


def timeit(label, fn, images):
    start = time.perf_counter()
    out = [fn(img) for img in images]
    per_img = (time.perf_counter() - start) / len(images) * 1000
    print(f"{label:<28} {per_img:10.2f} ms/image")
    return out


def main():
    t0 = time.perf_counter()
    _, y_val, val_images = load_split("val")
    print(f"load_split('val'): {time.perf_counter() - t0:.1f}s "
          f"({len(val_images)} images)\n")

    imgs = list(val_images[:N])
    first = imgs[0]
    print(f"Sample image: type={type(first).__name__}, "
          f"shape={getattr(first, 'shape', None)}, "
          f"dtype={getattr(first, 'dtype', None)}\n")

    print(f"{'stage':<28} {'time':>10}")
    print("-" * 42)
    timeit("mean_filter", lambda i: mean_filter(i, KERNEL_SIZE), imgs)
    timeit("gaussian_filter", gaussian_filter, imgs)
    timeit("median_filter", lambda i: median_filter(i, KERNEL_SIZE), imgs)
    timeit("histogram_equalization", histogram_equalization, imgs)
    timeit("contrast_stretching", contrast_stretching, imgs)
    timeit("intensity_normalization", intensity_normalization, imgs)

    for res in [(64, 64), (96, 96), (128, 128)]:
        resized = timeit(f"resize {res[0]}x{res[1]}",
                         lambda i, r=res: resize_image(i, r), imgs)
        timeit(f"HOG+features {res[0]}x{res[1]}",
               lambda i: extract_handcrafted_features(i, hog_type="pooled"),
               resized)

    # Function-level breakdown of feature extraction at 64x64
    print("\nTop functions inside feature extraction (64x64):")
    resized = [resize_image(i, (64, 64)) for i in imgs]
    pr = cProfile.Profile()
    pr.enable()
    for r in resized:
        extract_handcrafted_features(r, hog_type="pooled")
    pr.disable()
    s = io.StringIO()
    pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(12)
    print(s.getvalue())


if __name__ == "__main__":
    main()