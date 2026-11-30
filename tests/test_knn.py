from src.data.load_dataset import load_split

X_train, y_train, train_images = load_split('train')
X_val, y_val, val_images = load_split('val')

print("X_train type:", type(X_train))
print("X_val type:", type(X_val))

print("X_train shape:", X_train.shape)
print("X_val shape:", X_val.shape)

print("\nFirst training row:")
print(X_train.iloc[0] if hasattr(X_train, "iloc") else X_train[0])

print("\nTraining data types:")
print(X_train.dtypes if hasattr(X_train, "dtypes") else X_train.dtype)