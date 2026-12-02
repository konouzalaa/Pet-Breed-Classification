
import numpy as np

from src.features.colour_features import colour_features
from src.features.lbp import lbp_features
from src.features.glcm import glcm_features
from src.features.hog import hog_features, pooled_hog_features


def extract_handcrafted_features(image, config):

    colour_config = config["colour"]
    lbp_config = config["lbp"]
    glcm_config = config["glcm"]
    hog_config = config["hog"]

    colour = colour_features(
        image,
        rgb_bins=colour_config["rgb_bins"],
        hue_bins=colour_config["hue_bins"]
    )

    lbp = lbp_features(
        image,
        P=lbp_config["pr"][0],
        R=lbp_config["pr"][1],
        grid=tuple(lbp_config["grid"])
    )

    glcm = glcm_features(
        image,
        distances=glcm_config["distances"],
        angles=glcm_config["angles"]
    )

    if config["hog_type"] == "standard":
        hog = hog_features(
            image,
            cell_size=hog_config["cell"],
            bins=hog_config["bins"],
            block_size=hog_config["block"]
        )

    elif config["hog_type"] == "pooled":
        hog = pooled_hog_features(
            image,
            cell_size=hog_config["cell"],
            bins=hog_config["bins"],
            pool_size=hog_config["pool"]
        )

    else:
        raise ValueError("Invalid HOG type")

    family_a = colour
    family_b = np.concatenate([lbp, glcm])
    family_c = hog

    return {
        "colour": colour,
        "lbp": lbp,
        "glcm": glcm,
        "hog": hog,
        "family_a": family_a,
        "family_b": family_b,
        "family_c": family_c,
        "all": np.concatenate([family_a, family_b, family_c])
    }
