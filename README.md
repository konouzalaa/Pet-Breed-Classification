# CSE480 - Computer Vision Project

## Project Overview

This project focuses on image classification using the Oxford-IIIT Pet Dataset.

The dataset contains 37 different cat and dog breeds. The project explores image preprocessing, feature extraction, feature selection, and classification techniques.

## Dataset

Dataset: Oxford-IIIT Pet Dataset

- 37 pet breeds
- Official training/validation and testing splits
- Images and annotations are stored locally.

The raw dataset is not included in this Git repository.

## Project Structure

- `configs/` - Configuration files
- `data/` - Dataset and split information
- `features/` - Extracted feature data
- `notebooks/` - Experiments and analysis
- `report/` - Project documentation and report
- `results/` - Experimental results
- `src/` - Project implementation
- `tests/` - Unit tests

## Environment

- Python 3.11
- OpenCV
- NumPy
- SciPy
- Scikit-learn
- PyTorch
- Torchvision

## Setup

1. Clone this repository.
2. Create and activate a Python virtual environment.
3. Install the required packages:

   `pip install -r requirements.txt`

4. Download and extract the Oxford-IIIT Pet Dataset into:

   `data/raw/oxford_iiit_pet/`

## Workflow

1. Dataset loading and verification
2. Image preprocessing
3. Feature extraction
4. Feature selection
5. Classification
6. Evaluation and comparison of results