import numpy as np

from src.features.colour_features import colour_features
from src.features.lbp import lbp_features
from src.features.glcm import glcm_features
from src.features.hog import hog_features, pooled_hog_features

def extract_handcrafted_features(image, hog_type="standard"):

    # Family A: Colour features
    colour = colour_features(image)

    # Family B: Texture features
    lbp = lbp_features(image)
    glcm = glcm_features(image)

    # Family C: HOG features
    if hog_type == "standard":
        hog = hog_features(image)

    elif hog_type == "pooled":
        hog = pooled_hog_features(image)

    else:
        raise ValueError(
            "hog_type must be either 'standard' or 'pooled'"
        )

    # Combine features within each family
    family_a = colour
    family_b = np.concatenate([lbp, glcm])
    family_c = hog

    # Combine all three families
    all_features = np.concatenate([
        family_a,
        family_b,
        family_c
    ])

    return {
        "colour": colour,
        "lbp": lbp,
        "glcm": glcm,
        "hog": hog,
        "family_a": family_a,
        "family_b": family_b,
        "family_c": family_c,
        "all": all_features
    }
