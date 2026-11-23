import numpy as np
import cv2

def calculate_lbp(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    height, width = gray.shape

    lbp_image = np.zeros((height, width), dtype=np.uint8) # Creates an empty image for LBP codes
    
    neighbours = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, 1),
        (1, 1), (1, 0), (1, -1),
        (0, -1)
    ]# Clockwise neighbours starting from top-left

    for i in range(1, height - 1):   # Ignore border pixels because they have incomplete neighbourhoods
        for j in range(1, width - 1):
            center = gray[i, j]
            binary_code = 0
            for p, (di, dj) in enumerate(neighbours):
                neighbour = gray[i + di, j + dj]
                if neighbour >= center:
                    binary_code += 2 ** p
            lbp_image[i, j] = binary_code
    return lbp_image


def uniform_mapping():

    mapping = np.zeros(256, dtype=np.uint8)

    uniform_label = 0

    for code in range(256):

        # Convert decimal code into 8 binary bits
        bits = [(code >> p) & 1 for p in range(8)]

        # Count circular transitions between neighbouring bits
        transitions = 0

        for p in range(8):
            if bits[p] != bits[(p + 1) % 8]:
                transitions += 1

        # Give each uniform pattern its own label
        if transitions <= 2:
            mapping[code] = uniform_label
            uniform_label += 1

        # All non-uniform patterns share the last label
        else:
            mapping[code] = 58

    return mapping


def calculate_uniform_lbp(image):

    lbp_image = calculate_lbp(image)

    mapping = uniform_mapping()

    # Replace original LBP codes with uniform labels
    uniform_image = mapping[lbp_image]

    return uniform_image


def calculate_lbp_histogram(region):

    # Count occurrences of the 59 possible labels
    histogram = np.bincount(
        region.flatten(),
        minlength=59
    )
    histogram = histogram / region.size  # Normalize the histogram
    return histogram

def lbp_features(image):

    uniform_image = calculate_uniform_lbp(image)

    # Exclude border pixels that had no complete neighbourhood
    valid_image = uniform_image[1:-1, 1:-1]

    features = []

    # Histogram of the complete image
    full_histogram = calculate_lbp_histogram(valid_image)
    features.extend(full_histogram)

    # Divide image into a 2 x 2 grid
    rows = np.array_split(valid_image, 2, axis=0)
    grid_cells = []

    for row in rows:
        cells = np.array_split(row, 2, axis=1)
        grid_cells.extend(cells)

    # Histogram for each grid cell
    for cell in grid_cells:

        histogram = calculate_lbp_histogram(cell)

        features.extend(histogram)

    return np.array(features, dtype=np.float64)

