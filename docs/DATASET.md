# Dataset Documentation

## Dataset Information
- Name: ASL Alphabet
- Creator: Akash (Kaggle: grassknoted)
- Source: https://www.kaggle.com/datasets/grassknoted/asl-alphabet
- License: GNU General Public License v2.0 (GPL-2.0)

## Dataset Contents
The dataset contains 87,000 training images across 29 classes:
- 26 alphabet letters (A-Z)
- del
- nothing
- space

Each class contains 3,000 images.

## Image Properties
- Format: JPEG
- Dimensions: 200 x 200 pixels
- Color mode: RGB

## Local Directory
data/asl_alphabet_train/asl_alphabet_train/

## Validation
- 29 class folders verified.
- 3,000 images per class verified.
- 87,000 images in total.
- Sample image format, dimensions, and color mode verified.

## Notes
- Dataset files are excluded from Git using .gitignore.
- This dataset is for initial ASL alphabet model development.
- Real-world camera testing will require additional evaluation.
- Follow the GPL-2.0 license terms when using or distributing the dataset.

## Test Dataset
- Total images: 28
- 26 alphabet letters (A-Z)
- 1 nothing image
- 1 space image
- The del class is not included in the test dataset.

## Important Note
The test dataset contains only one image per class.
It is suitable for basic testing but not sufficient
for reliable model evaluation.
A separate validation dataset will be prepared.