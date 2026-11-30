import numpy as np

def calculate_euclidean_distances(X_train, x_test):

    differences = X_train - x_test
    squared = differences ** 2
    squared_sum = np.sum(squared, axis=1)

    distances = np.sqrt(squared_sum)
    return distances

def predict_one(X_train, y_train, x_test):

    distances = calculate_euclidean_distances(X_train, x_test)
    nearest_index = np.argmin(distances)
    nearest_distance = distances[nearest_index]
    prediction = y_train[nearest_index]
    return prediction

def predict_all(X_train, y_train, X_val):
    predictions = []
    for i in range(len(X_val)):
     prediction = predict_one(X_train, y_train, X_val[i])
     predictions.append(prediction)
    return predictions

