import pandas as pd #library to read and organize data
from sklearn.model_selection import train_test_split
df = pd.read_csv(
    'data/raw/oxford_iiit_pet/annotations/trainval.txt',
    sep=r'\s+',
    comment='#',
    header=None
)
X=df[0] #stores the image names
y=df[1] #stores the target labels(breed ids)
X_train, X_val, y_train, y_val= train_test_split(X,y, random_state=11, test_size=0.2, stratify=y) 
# Splits the data into 80% training and 20% validation while preserving breed proportions.
print(X_train.shape)
print(X_val.shape)

train_df = df[df[0].isin(X_train)]
print(train_df.shape)
val_df=df[df[0].isin(X_val)]
print(val_df.shape)
train_df.to_csv('data/splits/train.txt', sep=' ', header=False, index=False) # Saves the training annotations
val_df.to_csv('data/splits/val.txt', sep=' ', header=False, index=False) 
test_df = pd.read_csv(
    'data/raw/oxford_iiit_pet/annotations/test.txt',
    sep=r'\s+',
    comment='#',
    header=None
)

test_df.to_csv('data/splits/test.txt', sep=' ', header=False, index=False) # Saves a copy of the official test


print(y_train.value_counts().sort_index())
print(y_val.value_counts().sort_index())