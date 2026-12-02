import numpy as np

def mean_filter(image, kernel_size=3):
    padding = kernel_size // 2  # Calculate the padding needed

    if image.ndim == 2:
        padded_image = np.pad(image, padding, mode='constant')  # Add zero padding to a grayscale image
    else:
        padded_image = np.pad(image, ((padding, padding), (padding, padding), (0, 0)), mode='constant')  # Pad height and width only

    filtered_image = np.zeros_like(image)  # Create an empty output image

    for i in range(image.shape[0]):  
        for j in range(image.shape[1]): 
            neighborhood = padded_image[i:i+kernel_size, j:j+kernel_size] 

            if image.ndim == 2:
                filtered_image[i, j] = np.mean(neighborhood)  # Calculate the mean for a grayscale image
            else:
                filtered_image[i, j] = np.mean(neighborhood, axis=(0, 1))  # Calculate the mean for each RGB channel

    return filtered_image  

def gaussian_filter(image):
    kernel = np.array([[1, 2, 1],
                       [2, 4, 2],
                       [1, 2, 1]], dtype=np.float32) / 16  # Create and normalize the Gaussian kernel

    padding = 1  # Add one pixel around the image for a 3x3 kernel

    if image.ndim == 2:
        padded_image = np.pad(image, padding, mode='constant')  # Add zero padding to a grayscale image
    else:
        padded_image = np.pad(image, ((padding, padding), (padding, padding), (0, 0)), mode='constant')  # Pad image height and width without padding color channels

    filtered_image = np.zeros_like(image)  # Create an empty output image

    for i in range(image.shape[0]):  # Loop through image rows
        for j in range(image.shape[1]):  # Loop through image columns
            neighborhood = padded_image[i:i+3, j:j+3]  # Extract the 3x3 neighborhood

            if image.ndim == 2:
                filtered_image[i, j] = np.sum(neighborhood * kernel)  # Apply Gaussian weights and calculate the sum
            else:
                filtered_image[i, j] = np.sum(neighborhood * kernel[:, :, np.newaxis], axis=(0, 1))  # Apply Gaussian weights to each color channel

    return filtered_image 


def median_filter(image, kernel_size=3):
    padding = kernel_size // 2  # Calculate the padding needed
    if image.ndim == 2:
        padded_image = np.pad(image, padding, mode='constant')  # Add zero padding to a grayscale image
    else:
        padded_image = np.pad(image, ((padding, padding), (padding, padding), (0, 0)), mode='constant')  # Pad height and width only

    filtered_image = np.zeros_like(image)  # Create an empty output image

    for i in range(image.shape[0]):  
        for j in range(image.shape[1]):  
            neighborhood = padded_image[i:i+kernel_size, j:j+kernel_size] 

            if image.ndim == 2:
                filtered_image[i, j] = np.median(neighborhood)  # Calculate the median value
            else:
                filtered_image[i, j] = np.median(neighborhood, axis=(0, 1))  # Calculate the median separately for each color channel

    return filtered_image  
