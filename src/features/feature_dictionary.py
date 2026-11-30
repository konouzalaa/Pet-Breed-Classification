
import json
import os


def create_feature_dictionary(bovw_size):

    features = []

    def add_feature(name, method, computation, preprocessing, resolution):
        features.append({
            "index": len(features),
            "name": name,
            "method": method,
            "computation": computation,
            "preprocessing": preprocessing,
            "resolution": resolution
        })

    # Handcrafted features
    handcrafted_preprocessing = (
        "RGB input resized to 64x64; grayscale conversion where required"
    )

    # Colour features
    channels = ["R", "G", "B", "H", "S", "V"]
    statistics = ["mean", "standard_deviation", "skewness", "kurtosis"]

    for statistic in statistics:
        for channel in channels:
            add_feature(
                f"{channel}_{statistic}",
                "Colour",
                f"{statistic} of the {channel} channel",
                handcrafted_preprocessing,
                "64x64"
            )

    colour_histograms = ["R", "G", "B", "H"]

    for channel in colour_histograms:
        for bin_index in range(16):
            add_feature(
                f"{channel}_histogram_bin_{bin_index}",
                "Colour",
                f"Normalized 16-bin histogram of {channel}, bin {bin_index}",
                handcrafted_preprocessing,
                "64x64"
            )

    # LBP features
    regions = [
        "full_image",
        "top_left",
        "top_right",
        "bottom_left",
        "bottom_right"
    ]

    for region in regions:
        for bin_index in range(59):
            add_feature(
                f"LBP_{region}_bin_{bin_index}",
                "LBP",
                f"Normalized uniform LBP histogram, {region}, label {bin_index}",
                handcrafted_preprocessing,
                "64x64"
            )

    # GLCM features
    angles = [0, 45, 90, 135]
    glcm_statistics = [
        "contrast",
        "homogeneity",
        "energy",
        "correlation",
        "entropy"
    ]

    for angle in angles:
        for statistic in glcm_statistics:
            add_feature(
                f"GLCM_{statistic}_{angle}_degrees",
                "GLCM",
                f"{statistic} at distance 1 and angle {angle} degrees, 16 gray levels",
                handcrafted_preprocessing,
                "64x64"
            )

    # Pooled HOG features
    for row in range(4):
        for col in range(4):
            for bin_index in range(9):
                add_feature(
                    f"HOG_pooled_row_{row}_col_{col}_bin_{bin_index}",
                    "Pooled HOG",
                    f"Normalized orientation histogram, pooled region ({row}, {col}), orientation bin {bin_index}",
                    handcrafted_preprocessing,
                    "64x64"
                )

    # ViT features
    for feature_index in range(768):
        add_feature(
            f"ViT_embedding_{feature_index}",
            "ViT",
            f"Feature dimension {feature_index} of the frozen ViT-B/16 pooled embedding",
            "RGB input resized to 224x224 and ImageNet-normalized",
            "224x224"
        )

    # BoVW features
    for word_index in range(bovw_size):
        add_feature(
            f"BoVW_visual_word_{word_index}",
            "BoVW",
            f"L1-normalized histogram frequency of visual word {word_index}",
            "SIFT descriptors extracted from the original RGB images",
            "Original image resolution"
        )

    os.makedirs("data/features", exist_ok=True)

    output_path = (
        f"data/features/all_{bovw_size}_feature_dictionary.json"
    )

    with open(output_path, "w") as file:
        json.dump(features, file, indent=4)

    print(f"BoVW K={bovw_size}")
    print("Number of dictionary entries:", len(features))
    print("First feature:", features[0])
    print("Last feature:", features[-1])


if __name__ == "__main__":

    for bovw_size in [100, 200, 500]:
        create_feature_dictionary(bovw_size)
