import json
from pathlib import Path


RESULTS_DIR = Path("results")


def load_preprocessing_config():
    path = RESULTS_DIR / "preprocessing" / "best_preprocessing_config.json"

    with path.open("r") as file:
        return json.load(file)


def load_descriptor_config():
    path = RESULTS_DIR / "descriptors" / "best_descriptor_config.json"

    with path.open("r") as file:
        results = json.load(file)

    return results["best_accuracy"]


def load_final_config():
    preprocessing_results = load_preprocessing_config()
    descriptor_results = load_descriptor_config()

    preprocessing = preprocessing_results

    # Support both a direct preprocessing config and a results
    # structure containing best_accuracy.
    if "best_accuracy" in preprocessing_results:
        preprocessing = preprocessing_results["best_accuracy"]

    if "preprocessing" in preprocessing:
        preprocessing = preprocessing["preprocessing"]

    descriptors = descriptor_results["descriptors"]

    return {
        "preprocessing": preprocessing,
        "descriptors": descriptors,
        "hog_type": preprocessing["hog_type"],
        "knn_k": descriptor_results["knn_k"],
        "distance_metric": preprocessing["distance_metric"]
    }
