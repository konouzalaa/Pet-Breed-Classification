import cv2
from src.data.load_dataset import load_split


def resize_image(image, size):
    resized = cv2.resize(image, size)
    return resized

if __name__ == "__main__":
    size=(64,64)
    X_train, y_train, train_images = load_split('train')
    X_val, y_val, val_images = load_split('val')
    X_test, y_test, test_images = load_split('test')


    resized_train_images = []
    resized_val_images = []
    resized_test_images = []

    for image in train_images:
        resized = resize_image(image,size)
        resized_train_images.append(resized)

    for image in val_images:
        resized = resize_image(image,size)
        resized_val_images.append(resized)

    for image in test_images:
        resized = resize_image(image,size)
        resized_test_images.append(resized)
        
    print("Resized image shape:", resized_train_images[0].shape)
    print("Number of resized images:", len(resized_train_images))

    print("Resized val image shape:", resized_val_images[0].shape)
    print("Number of resized images:", len(resized_val_images))

    print("Resized test image shape:", resized_test_images[0].shape)
    print("Number of resized images:", len(resized_test_images))

