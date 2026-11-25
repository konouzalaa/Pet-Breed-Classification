import numpy as np
from src.features.sift import extract_sift_features

def collect_sift_descriptors(images, max_descriptors=200):
    all_descriptors = []

    for image in images:
        keypoints, descriptors = extract_sift_features(image)

        if len(descriptors) > max_descriptors:
            indices = np.random.choice(
                len(descriptors),
                max_descriptors,
                replace=False
            )
            descriptors = descriptors[indices]

        all_descriptors.append(descriptors)

    all_descriptors = np.vstack(all_descriptors)
    return all_descriptors

def sample_descriptors(descriptors, sample_size=100000):
 indices = np.random.choice(len(descriptors), sample_size, replace=False)
 sampled_descriptors = descriptors[indices]
 return sampled_descriptors


if __name__ == "__main__":
    from src.data.load_dataset import load_split
    X, y, images = load_split('train')

    descriptors = collect_sift_descriptors(images)
    print("Collected descriptors shape:", descriptors.shape)

    sampled_descriptors = sample_descriptors(descriptors)
    print("Sampled descriptors shape:", sampled_descriptors.shape)