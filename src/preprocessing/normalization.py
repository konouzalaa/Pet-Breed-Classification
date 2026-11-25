import numpy as np
import cv2

def intensity_normalization(image):
    hsv_image = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)  # Convert RGB to HSV

    v_channel = hsv_image[:, :, 2]  # Extract the Value (brightness) channel

    minimum = np.min(v_channel)  # Find minimum brightness
    maximum = np.max(v_channel)  # Find maximum brightness

    if maximum == minimum:
        return image  # Avoid division by zero

    normalized = (v_channel - minimum) / (maximum - minimum)  # Normalize to range 0–1
    normalized = normalized * 255  # Scale to range 0–255

    hsv_image[:, :, 2] = normalized.astype(np.uint8)  # Replace the original V channel

    normalized_image = cv2.cvtColor(hsv_image, cv2.COLOR_HSV2RGB)  # Convert back to RGB

    return normalized_image
