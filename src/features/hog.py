import numpy as np
import cv2

def calculate_gradients(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    gray = gray.astype(np.float64)  # Convert to float so gradient calculations retain decimal values
    gy, gx = np.gradient(gray)  # Calculate horizontal and vertical intensity changes
    magnitude = np.sqrt(gx ** 2 + gy ** 2) # Calculate gradient magnitude
    orientation = np.degrees(np.arctan2(gy, gx))  # Calculate gradient orientation in degrees
    orientation = orientation % 180  # Use unsigned orientations between 0 and 180 degrees
    return magnitude, orientation

def calculate_cell_histograms(magnitude, orientation, cell_size=8, bins=9):
    height, width = magnitude.shape

    # Use only complete cells
    cell_rows = height // cell_size
    cell_cols = width // cell_size
    used_height = cell_rows * cell_size
    used_width = cell_cols * cell_size

    magnitude = magnitude[:used_height, :used_width]
    orientation = orientation[:used_height, :used_width]

    # Initialize one histogram for each cell
    histograms = np.zeros((cell_rows, cell_cols, bins), dtype=np.float64)
    bin_width = 180 / bins

    for row in range(cell_rows):
        for col in range(cell_cols):
            # Extract one cell
            cell_magnitude = magnitude[row * cell_size:(row + 1) * cell_size, col * cell_size:(col + 1) * cell_size]

            cell_orientation = orientation[row * cell_size:(row + 1) * cell_size, col * cell_size:(col + 1) * cell_size]
            bin_position = cell_orientation / bin_width # Convert orientations to continuous bin positions

            lower_bin = np.floor(bin_position).astype(int) % bins
            upper_bin = (lower_bin + 1) % bins

            # Calculate how much magnitude goes to each bin
            upper_weight = bin_position - np.floor(bin_position)
            lower_weight = 1 - upper_weight

            # Add each pixel's magnitude to its two neighbouring bins
            np.add.at(histograms[row, col], lower_bin.flatten(),(cell_magnitude * lower_weight).flatten())
            np.add.at(histograms[row, col], upper_bin.flatten(),(cell_magnitude * upper_weight).flatten())
    return histograms

def normalize_blocks(histograms, block_size=2):
    cell_rows, cell_cols, bins = histograms.shape

    # Calculate number of overlapping blocks
    block_rows = cell_rows - block_size + 1
    block_cols = cell_cols - block_size + 1
    features = []
    # Move the block one cell at a time
    for row in range(block_rows):
        for col in range(block_cols):
            
            block = histograms[row:row + block_size,col:col + block_size,:] # Extract neighbouring cell histograms

            block_vector = block.flatten() # Convert block into a one-dimensional vector
           
            norm = np.sqrt(np.sum(block_vector ** 2) + 1e-6)  # First L2 normalization
            normalized = block_vector / norm

            normalized = np.clip(normalized, 0, 0.2) # L2-Hys clipping

            norm = np.sqrt(np.sum(normalized ** 2) + 1e-6)  # Renormalize after clipping
            normalized = normalized / norm
            features.extend(normalized)

    return np.array(features, dtype=np.float64)

def hog_features(image, cell_size=8, bins=9, block_size=2):

    magnitude, orientation = calculate_gradients(image) #Calculate gradient magnitude and orientation
    histograms = calculate_cell_histograms(magnitude, orientation, cell_size, bins) #Calculate orientation histograms for each cell
    features = normalize_blocks(histograms, block_size) # Normalize overlapping blocks
    return features

def pooled_hog_features(image, cell_size=8, bins=9, pool_size=2):

    magnitude, orientation = calculate_gradients(image) #Calculate gradient magnitude and orientation
    histograms = calculate_cell_histograms(magnitude, orientation, cell_size, bins) # Calculate cell histograms
    cell_rows, cell_cols, _ = histograms.shape

    # Keep complete pooling regions
    pooled_rows = cell_rows // pool_size
    pooled_cols = cell_cols // pool_size

    used_rows = pooled_rows * pool_size
    used_cols = pooled_cols * pool_size
    histograms = histograms[:used_rows,:used_cols,:]

    # Combine neighbouring cell histograms
    pooled = histograms.reshape(pooled_rows, pool_size, pooled_cols, pool_size, bins).mean(axis=(1, 3))

    # Normalize each pooled histogram
    norms = np.sqrt(np.sum(pooled ** 2, axis=2, keepdims=True) + 1e-6)
    pooled = pooled / norms
    return pooled.flatten()
