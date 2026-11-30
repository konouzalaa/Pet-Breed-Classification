import numpy as np
import os

def combine_handcrafted_features(split_name):

    feature_path = "data/features"

    colour = np.load(
        f"{feature_path}/handcrafted_colour_{split_name}.npy"
    )

    lbp = np.load(
        f"{feature_path}/handcrafted_lbp_{split_name}.npy"
    )

    glcm = np.load(
        f"{feature_path}/handcrafted_glcm_{split_name}.npy"
    )

    pooled_hog = np.load(
        f"{feature_path}/handcrafted_pooled_hog_{split_name}.npy"
    )

    all_features = np.concatenate(
        [colour, lbp, glcm, pooled_hog],
        axis=1
    )

    np.save(
        f"{feature_path}/handcrafted_all_{split_name}.npy",
        all_features
    )
    return all_features


def combine_all_features(split_name, bovw_size):

    feature_path = "data/features"

    handcrafted = np.load(
        f"{feature_path}/handcrafted_all_{split_name}.npy"
    )

    vit = np.load(
        f"{feature_path}/vit_{split_name}.npy"
    )

    bovw = np.load(
        f"{feature_path}/bovw_{bovw_size}_{split_name}.npy"
    )

    handcrafted_labels = np.load(
        f"{feature_path}/handcrafted_{split_name}_labels.npy"
    )

    vit_labels = np.load(
        f"{feature_path}/vit_{split_name}_labels.npy"
    )

    bovw_labels = np.load(
        f"{feature_path}/bovw_{bovw_size}_{split_name}_labels.npy"
    )

    assert np.array_equal(handcrafted_labels, vit_labels)
    assert np.array_equal(handcrafted_labels, bovw_labels)

    all_features = np.concatenate(
        [handcrafted, vit, bovw],
        axis=1
    )

    np.save(
        f"{feature_path}/all_{bovw_size}_{split_name}.npy",
        all_features
    )

    np.save(
        f"{feature_path}/all_{bovw_size}_{split_name}_labels.npy",
        handcrafted_labels
    )
    return all_features