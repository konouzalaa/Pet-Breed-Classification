from turtle import distance

import numpy as np
import cv2

def calculate_glcm(image, distance=1, angle=0, levels=16):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    quantized = ( gray.astype(np.int32) * levels) // 256  # Reduce intensity values to the selected number of gray levels
    offsets = {0: (0, 1),45: (-1, 1), 90: (-1, 0),135: (-1, -1) } # Define pixel offsets for each angle
    dy, dx = np.array(offsets[angle]) * distance    
    height, width = quantized.shape
    # Determine valid pixel regions without wrapping around image borders
    if dy >= 0:
        rows_1 = slice(0, height - dy)
        rows_2 = slice(dy, height)
    else:
        rows_1 = slice(-dy, height)
        rows_2 = slice(0, height + dy)

    if dx >= 0:
        cols_1 = slice(0, width - dx)
        cols_2 = slice(dx, width)
    else:
        cols_1 = slice(-dx, width)
        cols_2 = slice(0, width + dx)

    # Get neighbouring pixel pairs
    first = quantized[rows_1, cols_1]
    second = quantized[rows_2, cols_2]

    # Initialize the GLCM matrix
    glcm = np.zeros(
        (levels, levels),
        dtype=np.float64
    )

    # Count how often each gray-level pair occurs
    np.add.at(glcm, (first, second), 1)

    # Make the matrix symmetric
    glcm = glcm + glcm.T

    # Normalize the matrix so its values sum to 1
    total = np.sum(glcm)

    if total > 0:
        glcm = glcm / total

    return glcm
def calculate_glcm_statistics(glcm):
    levels = glcm.shape[0]

    # Create coordinate matrices
    i, j = np.indices(glcm.shape)

    # Contrast: measures local intensity variation
    contrast = np.sum(glcm * (i - j) ** 2)

    # Homogeneity: measures how close values are to the diagonal
    homogeneity = np.sum(
        glcm / (1 + (i - j) ** 2)
    )

    # Energy: square root of angular second moment
    energy = np.sqrt(np.sum(glcm ** 2))

    # Calculate marginal probabilities
    px = np.sum(glcm, axis=1)
    py = np.sum(glcm, axis=0)

    # Calculate mean gray levels
    mean_x = np.sum(np.arange(levels) * px)
    mean_y = np.sum(np.arange(levels) * py)

    # Calculate standard deviations
    std_x = np.sqrt(
        np.sum(((np.arange(levels) - mean_x) ** 2) * px)
    )

    std_y = np.sqrt(
        np.sum(((np.arange(levels) - mean_y) ** 2) * py)
    )

    # Correlation: measures the relationship between neighbouring levels
    if std_x == 0 or std_y == 0:
        correlation = 1.0
    else:
        correlation = np.sum(
            glcm * (i - mean_x) * (j - mean_y)
        ) / (std_x * std_y)

    # Entropy: measures texture randomness
    nonzero = glcm[glcm > 0]

    entropy = -np.sum(
        nonzero * np.log2(nonzero)
    )
    return [contrast,homogeneity,energy,correlation,entropy]

def glcm_features(image, distances=None, angles=None):

    if distances is None:
        distances = [1]

    if angles is None:
        angles = [0, 45, 90, 135]

    features = []

    for distance in distances:
        for angle in angles:

            glcm = calculate_glcm(
                image,
                distance=distance,
                angle=angle,
                levels=16
            )

            statistics = calculate_glcm_statistics(glcm)
            features.extend(statistics)

    return np.array(features, dtype=np.float64)
