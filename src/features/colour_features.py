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

def calculate_colour_histograms(image, rgb_bins, hue_bins):

    hsv_image = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)

    rgb_channels = cv2.split(image)
    hue_channel = hsv_image[:, :, 0]

    histograms = []
    for channel in rgb_channels:
      histogram = calculate_feature_histogram(channel, rgb_bins, (0, 256))
      histogram = histogram / channel.size  # Normalize the histogram
      histograms.extend(histogram)

    hue_histogram = calculate_feature_histogram(hue_channel, hue_bins, (0, 180))
    hue_histogram = hue_histogram / hue_channel.size  # Normalize the histogram
    histograms.extend(hue_histogram)
    return histograms

def colour_features(image, rgb_bins=16, hue_bins=16):

    statistics = calculate_statistics(image)
    histograms = calculate_colour_histograms(image, rgb_bins, hue_bins)

    features = statistics + histograms

    return np.array(features, dtype=np.float64)