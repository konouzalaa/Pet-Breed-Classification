import pandas as pd
import cv2
import os

images_path = 'data/raw/oxford_iiit_pet/images'  # Defines the directory containing the images.

def load_images(image_names):  # Defines a function to load images from their names.
    images = []  # Creates an empty list to store images.

    for name in image_names:  
        image_path = os.path.join(images_path, name + '.jpg')  
        image = cv2.imread(image_path)  

        if image is None:  # Checks whether the image failed to load.
            raise FileNotFoundError(f"Could not load image: {image_path}")  

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # Converts BGR to RGB.
        images.append(image)  

    return images  

def load_split(split_name):  # function to load a complete dataset split.
    split_df = pd.read_csv(f'data/splits/{split_name}.txt', sep=r'\s+', header=None)  
    X = split_df[0]  
    y = split_df[1] 
    images = load_images(X) 

    return X, y, images  

if __name__ == "__main__":  # Runs this section only when this file is executed directly.
    X_train, y_train, train_images = load_split('train')  
    X_val, y_val, val_images = load_split('val')  
    X_test, y_test, test_images = load_split('test') 

    print("Training images:", len(train_images))  
    print("Validation images:", len(val_images))  
    print("Testing images:", len(test_images)) 
    print("First image shape:", train_images[0].shape)  
    print("First training label:", y_train.iloc[0])  
