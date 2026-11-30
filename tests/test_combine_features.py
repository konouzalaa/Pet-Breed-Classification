
from src.features.combine_features import (
    combine_handcrafted_features,
    combine_all_features
)

if __name__ == "__main__":

    for split_name in ["train", "val", "test"]:

        features = combine_handcrafted_features(split_name)

        print(
            f"Handcrafted {split_name.upper()}:",
            features.shape
        )

    for bovw_size in [100, 200, 500]:

        for split_name in ["train", "val", "test"]:

            features = combine_all_features(
                split_name,
                bovw_size
            )

            print(
                f"ALL K={bovw_size} {split_name.upper()}:",
                features.shape
            )
