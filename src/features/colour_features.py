import numpy as np
import cv2

def calculate_statistics(image):

    hsv_image = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    rgb_channels = cv2.split(image)
    hsv_channels = cv2.split(hsv_image)
    channels = rgb_channels + hsv_channels

    means =[]
    stds =[]
    skews =[]
    kurtoses =[]

    for channel in channels:
        mean = np.mean(channel)
        means.append(mean)

        std = np.std(channel)
        stds.append(std)
        if std == 0:
            skew = 0
            kurtosis = 0
        else:
            skew = np.mean(((channel - mean) / std) ** 3)
            kurtosis = np.mean(((channel - mean) / std) ** 4) - 3

        skews.append(skew)
        kurtoses.append(kurtosis)
    features = means + stds + skews + kurtoses
    return features

def calculate_feature_histogram(channel, bins,value_range):
    histogram = np.histogram(channel, bins=bins, range=value_range)[0]
    return histogram