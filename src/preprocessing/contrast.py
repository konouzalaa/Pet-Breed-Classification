import numpy as np
import cv2

def calculate_histogram(image):
    histogram = np.zeros(256, dtype=int)  # Create 256 intensity bins

    for pixel in image.flatten():  # Loop through all pixels
        histogram[pixel] += 1  # Count each intensity

    return histogram

def histogram_equalization(image):
    hsv_image = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)  # Convert RGB to HSV

    v_channel = hsv_image[:, :, 2]  # Extract brightness channel

    histogram = calculate_histogram(v_channel)  # Calculate histogram

    cdf = np.cumsum(histogram)  # Calculate cumulative distribution
    cdf_min = cdf[cdf > 0].min()  # Find minimum nonzero CDF value

    total_pixels = v_channel.size  # Calculate total number of pixels

    if total_pixels - cdf_min == 0:
        return image

    eq_mapping = ((cdf - cdf_min) / (total_pixels - cdf_min)) * 255  # Calculate mapping
    eq_mapping = np.clip(eq_mapping, 0, 255).astype(np.uint8)  # Convert to uint8

    equalized_v = eq_mapping[v_channel]  # Apply mapping to pixel intensities

    hsv_image[:, :, 2] = equalized_v  # Update V channel

    equalized_image = cv2.cvtColor(hsv_image, cv2.COLOR_HSV2RGB)  # Convert back to RGB

    return equalized_image

def contrast_stretching(image):
    hsv_image = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)  # Convert RGB to HSV
    v_channel = hsv_image[:, :, 2]  # Extract brightness channel
    r_min= np.percentile(v_channel,2)
    r_max=np.percentile(v_channel,98)

    if r_max - r_min == 0: # avoid divison by zero
            return image

    I_new = ((v_channel - r_min) / (r_max - r_min)) * 255  # Calculate mapping
    I_new = np.clip(I_new, 0, 255).astype(np.uint8)  # Convert to uint8

    hsv_image[:, :, 2] = I_new # Update V channel
    
    stretched_image = cv2.cvtColor(hsv_image, cv2.COLOR_HSV2RGB)
    return stretched_image
