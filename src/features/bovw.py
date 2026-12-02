import numpy as np
import cv2
import os
from src.features.sift import extract_sift_features
import torch



def collect_sift_descriptors(images, max_descriptors=200):
    all_descriptors = []

    for image in images:
        keypoints, descriptors = extract_sift_features(image)

        if len(descriptors) > max_descriptors:
            indices = np.random.choice(
                len(descriptors),
                max_descriptors,
                replace=False
            )# todo: add seed for randomness
            descriptors = descriptors[indices]

        all_descriptors.append(descriptors)

    all_descriptors = np.vstack(all_descriptors)
    return all_descriptors

def sample_descriptors(descriptors, sample_size=100000):
 indices = np.random.choice(len(descriptors), sample_size, replace=False) #todo: add seed for randomness
 sampled_descriptors = descriptors[indices]
 return sampled_descriptors

def build_vocabulary(sampled_descriptors, num_clusters=100):
   sampled_descriptors = np.float32(sampled_descriptors) # to guarantee it's float32 which compatiable numpy
   criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
   flags = cv2.KMEANS_PP_CENTERS 

   RANDOM_SEED = 42  # Set a random seed for reproducibility
   cv2.setRNGSeed(RANDOM_SEED)

   compactness, labels, centers = cv2.kmeans(
    sampled_descriptors.astype(np.float32),
    num_clusters,
    None,
    criteria,
    3,
    flags)
   return centers

def assign_visual_words(descriptors, vocabulary, batch_size=8192, device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
    if len(descriptors) == 0:
        return np.empty(0, dtype=np.int64)

    descriptors = torch.as_tensor(
        descriptors, dtype=torch.float32, device=device
    )
    vocabulary = torch.as_tensor(
        vocabulary, dtype=torch.float32, device=device
    )

    vocabulary_norms = (vocabulary ** 2).sum(dim=1)

    word_assignments = []

    for start in range(0, len(descriptors), batch_size):
        batch = descriptors[start:start + batch_size]

        distances = (
            (batch ** 2).sum(dim=1, keepdim=True)
            + vocabulary_norms.unsqueeze(0)
            - 2 * batch @ vocabulary.T
        )

        nearest_words = distances.argmin(dim=1)
        word_assignments.append(nearest_words.cpu())

    return torch.cat(word_assignments).numpy()

def create_bovw_histogram(descriptors, vocabulary):

    indices = assign_visual_words(descriptors, vocabulary)
    histogram = np.bincount(indices, minlength=len(vocabulary))
    histogram = histogram.astype(np.float32)
    total = np.sum(histogram)

    if total > 0:
        histogram = histogram / total

    return histogram

def extract_bovw_features(images, vocabulary):
    import time

    all_features = []
    start_time = time.perf_counter()

    for image in images:
        keypoints, descriptors = extract_sift_features(image)
        histogram = create_bovw_histogram(descriptors, vocabulary)
        all_features.append(histogram)

    elapsed_time = time.perf_counter() - start_time
    time_per_image = elapsed_time / len(images) if images else 0    

    print(f"Total extraction time: {elapsed_time:.2f} seconds")
    print(f"Time per image: {time_per_image:.6f} seconds")

    return np.array(all_features)

if __name__ == "__main__":
    from src.data.load_dataset import load_split

    os.makedirs("data/features", exist_ok=True)

    # Load dataset splits
    X, y, images = load_split('train')
    X_val, y_val, val_images = load_split('val')
    X_test, y_test, test_images = load_split('test')

    # Load or create shared descriptor sample
    sample_path = "data/features/bovw_sampled_descriptors.npy"

    if os.path.exists(sample_path):
        sampled_descriptors = np.load(sample_path)
        print("Loaded sampled descriptors:", sampled_descriptors.shape)

    else:
        descriptors = collect_sift_descriptors(images)
        print("Collected descriptors:", descriptors.shape)

        sampled_descriptors = sample_descriptors(descriptors)
        np.save(sample_path, sampled_descriptors)
        print("Sampled descriptors saved:", sampled_descriptors.shape)

    # Build or load vocabularies
    for k in [100, 200, 500]:

        vocabulary_path = f"data/features/bovw_{k}_vocabulary.npy"

        if os.path.exists(vocabulary_path):
            vocabulary = np.load(vocabulary_path)
            print(f"Loaded K={k} vocabulary:", vocabulary.shape)

        else:
            vocabulary = build_vocabulary(
                sampled_descriptors,
                num_clusters=k
            )
            np.save(vocabulary_path, vocabulary)
            print(f"Built and saved K={k} vocabulary:", vocabulary.shape)
        
        # Extract TRAIN features
        train_path = f"data/features/bovw_{k}_train.npy"

        if os.path.exists(train_path):
            train_features = np.load(train_path)
            print(f"Loaded K={k} TRAIN:", train_features.shape)
        else:
            train_features = extract_bovw_features(images, vocabulary)
            np.save(train_path, train_features)
            print(f"Extracted K={k} TRAIN:", train_features.shape)

        np.save(
            f"data/features/bovw_{k}_train_labels.npy",
            y.to_numpy()
        )

        # Extract VAL features
        val_path = f"data/features/bovw_{k}_val.npy"

        if os.path.exists(val_path):
            val_features = np.load(val_path)
            print(f"Loaded K={k} VAL:", val_features.shape)
        else:
            val_features = extract_bovw_features(val_images, vocabulary)
            np.save(val_path, val_features)
            print(f"Extracted K={k} VAL:", val_features.shape)

        np.save(
            f"data/features/bovw_{k}_val_labels.npy",
            y_val.to_numpy()
        )

        # Extract TEST features
        test_path = f"data/features/bovw_{k}_test.npy"

        if os.path.exists(test_path):
            test_features = np.load(test_path)
            print(f"Loaded K={k} TEST:", test_features.shape)
        else:
            test_features = extract_bovw_features(test_images, vocabulary)
            np.save(test_path, test_features)
            print(f"Extracted K={k} TEST:", test_features.shape)

        np.save(
            f"data/features/bovw_{k}_test_labels.npy",
            y_test.to_numpy()
        )   
            # Visualize K-Means clusters using PCA
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA

    for k in [100, 200, 500]:

        # Load vocabulary
        vocabulary = np.load(f"data/features/bovw_{k}_vocabulary.npy")

        # Reduce descriptors and cluster centers to 2D
        pca = PCA(n_components=2, random_state=42)
        reduced_descriptors = pca.fit_transform(sampled_descriptors)
        reduced_centers = pca.transform(vocabulary)

        # Plot
        plt.figure(figsize=(12, 8))

        plt.scatter(
            reduced_descriptors[:, 0],
            reduced_descriptors[:, 1],
            s=5,
            alpha=0.15,
            label="SIFT Descriptors"
        )

        plt.scatter(
            reduced_centers[:, 0],
            reduced_centers[:, 1],
            s=70,
            marker="X",
            edgecolors="black",
            label="Cluster Centers"
        )

        plt.title(f"K-Means Clustering Visualization (K={k})")
        plt.xlabel("PCA Component 1")
        plt.ylabel("PCA Component 2")
        plt.legend()
        plt.grid(alpha=0.2)
        plt.tight_layout()

        plt.savefig(f"data/features/bovw_{k}_clusters.png", dpi=300)
        plt.show()
        plt.close()
