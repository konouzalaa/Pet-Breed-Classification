import numpy as np
import cv2

def calculate_lbp(image, P=8, R=1):

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    height, width = gray.shape

    lbp_image = np.zeros((height, width), dtype=np.uint8)

    angles = 2 * np.pi * np.arange(P) / P

    # Circular neighbourhood coordinates
    neighbours = [
        (-R * np.sin(angle), R * np.cos(angle))
        for angle in angles
    ]

    for i in range(R, height - R):
        for j in range(R, width - R):

            center = gray[i, j]
            binary_code = 0

            for p, (di, dj) in enumerate(neighbours):

                ni = int(round(i + di))
                nj = int(round(j + dj))

                neighbour = gray[ni, nj]

                if neighbour >= center:
                    binary_code |= (1 << p)

            lbp_image[i, j] = binary_code

    return lbp_image


def uniform_mapping(P=8):

    num_patterns = 2 ** P
    mapping = np.zeros(num_patterns, dtype=np.int32)

    uniform_label = 0

    for code in range(num_patterns):

        bits = [(code >> p) & 1 for p in range(P)]

        transitions = sum(
            bits[p] != bits[(p + 1) % P]
            for p in range(P)
        )

        if transitions <= 2:
            mapping[code] = uniform_label
            uniform_label += 1
        else:
            mapping[code] = -1

    # Assign all non-uniform patterns to the final bin
    non_uniform_label = uniform_label
    mapping[mapping == -1] = non_uniform_label

    return mapping, non_uniform_label + 1


def calculate_uniform_lbp(image, P=8, R=1):

    lbp_image = calculate_lbp(image, P=P, R=R)

    mapping, _ = uniform_mapping(P=P)

    uniform_image = mapping[lbp_image]

    return uniform_image.astype(np.uint8)


def calculate_lbp_histogram(region, num_bins=59):

    histogram = np.bincount(
        region.flatten(),
        minlength=num_bins
    )

    histogram = histogram / region.size

    return histogram

def lbp_features(image, P=8, R=1, grid=(2, 2)):

    uniform_image = calculate_uniform_lbp(
        image,
        P=P,
        R=R
    )

    # Exclude the border where neighbourhoods are incomplete
    valid_image = uniform_image[R:-R, R:-R]

    _, num_bins = uniform_mapping(P=P)

    features = []

    # Full-image histogram
    full_histogram = calculate_lbp_histogram(
        valid_image,
        num_bins
    )

    features.extend(full_histogram)

    # Spatial grid histograms
    rows = np.array_split(valid_image, grid[0], axis=0)

    for row in rows:

        cells = np.array_split(row, grid[1], axis=1)

        for cell in cells:

            histogram = calculate_lbp_histogram(
                cell,
                num_bins
            )

            features.extend(histogram)

    return np.array(features, dtype=np.float64)

