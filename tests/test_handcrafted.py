import numpy as np
import cv2
import time
import os

from src.data.load_dataset import load_split
from src.features.colour_features import colour_features
from src.features.lbp import lbp_features
from src.features.glcm import glcm_features
from src.features.hog import hog_features, pooled_hog_features


if __name__ == "__main__":

    os.makedirs("data/features", exist_ok=True)

    for split_name in ["train", "val", "test"]:

        X, y, images = load_split(split_name)

        colour_matrix = []
        lbp_matrix = []
        glcm_matrix = []
        hog_matrix = []
        pooled_hog_matrix = []

        start_time = time.time()

        for image in images:
            image = cv2.resize(image, (64, 64))

            colour_matrix.append(colour_features(image))
            lbp_matrix.append(lbp_features(image))
            glcm_matrix.append(glcm_features(image))
            hog_matrix.append(hog_features(image))
            pooled_hog_matrix.append(pooled_hog_features(image))

        colour_matrix = np.array(colour_matrix)
        lbp_matrix = np.array(lbp_matrix)
        glcm_matrix = np.array(glcm_matrix)
        hog_matrix = np.array(hog_matrix)
        pooled_hog_matrix = np.array(pooled_hog_matrix)

        matrices = {
            "colour": colour_matrix,
            "lbp": lbp_matrix,
            "glcm": glcm_matrix,
            "hog": hog_matrix,
            "pooled_hog": pooled_hog_matrix
        }

        for feature_name, matrix in matrices.items():
            np.save(
                f"data/features/handcrafted_{feature_name}_{split_name}.npy",
                matrix
            )

        np.save(
            f"data/features/handcrafted_{split_name}_labels.npy",
            np.array(y)
        )

        np.save(
            f"data/features/handcrafted_{split_name}_names.npy",
            np.array(X)
        )

        elapsed_time = time.time() - start_time

        print(f"\n{split_name.upper()} SPLIT")
        print("Colour:", colour_matrix.shape)
        print("LBP:", lbp_matrix.shape)
        print("GLCM:", glcm_matrix.shape)
        print("HOG:", hog_matrix.shape)
        print("Pooled HOG:", pooled_hog_matrix.shape)
        print("Total extraction time:", elapsed_time)
        print("Time per image:", elapsed_time / len(images))