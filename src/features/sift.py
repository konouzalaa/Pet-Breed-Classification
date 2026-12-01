import cv2
import numpy as np

def extract_sift_features(image):

    sift = cv2.SIFT_create()
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    keypoints, descriptors = sift.detectAndCompute(gray, None)
    if descriptors is None:
     return keypoints, np.empty((0, 128), dtype=np.float32)
    return keypoints, descriptors

#testttt
if __name__ == "__main__":
    from src.data.load_dataset import load_split

    x, y, images = load_split('train')

    keypoints, descriptors = extract_sift_features(images[0])

    print("Number of keypoints:", len(keypoints))
    print("Descriptors shape:", descriptors.shape)