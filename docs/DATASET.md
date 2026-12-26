\# Dataset Documentation



\## Dataset Information



\- \*\*Name:\*\* ASL Alphabet

\- \*\*Creator:\*\* Akash (Kaggle: grassknoted)

\- \*\*Source:\*\* https://www.kaggle.com/datasets/grassknoted/asl-alphabet

\- \*\*License:\*\* GNU General Public License v2.0 (GPL-2.0)



\## Dataset Contents



The dataset contains 87,000 training images across 29 classes:



\- 26 alphabet letters (A-Z)

\- del

\- nothing

\- space



Each class contains 3,000 images.



\## Image Properties



\- \*\*Format:\*\* JPEG

\- \*\*Dimensions:\*\* 200 x 200 pixels

\- \*\*Color mode:\*\* RGB



\## Local Directory



`data/asl\_alphabet\_train/asl\_alphabet\_train/`



\## Validation



\- 29 class folders verified.

\- 3,000 images per class verified.

\- 87,000 images in total.

\- Sample image format, dimensions, and color mode verified.



\## Notes



\- Dataset files are excluded from Git using `.gitignore`.

\- This dataset is for initial ASL alphabet model development.

\- Real-world camera testing will require additional evaluation.

\- Follow the GPL-2.0 license terms when using or distributing the dataset.



\## Test Dataset



\- Total images: 28

\- 26 alphabet letters (A-Z)

\- 1 nothing image

\- 1 space image

\- The del class is not included in the test dataset.



\## Important Note



The test dataset contains only one image per class.

It is suitable for basic testing but not sufficient for reliable model evaluation.

A separate validation dataset has been prepared.



\## Dataset Splitting



The training dataset was divided into training and validation sets using a stratified 80/20 split.



\- Total images: 87,000

\- Training images: 69,600 (80%)

\- Validation images: 17,400 (20%)

\- Training images per class: 2,400

\- Validation images per class: 600

\- Number of classes: 29

\- Random state: 42

\- Duplicate images between training and validation sets: 0



All 29 classes have equal numbers of training and validation images.



\## Dataset Preparation



The dataset preparation script is located at:



`src/utils/prepare\_dataset.py`



The script creates:



\- `data/splits/train.json`

\- `data/splits/validation.json`



These files contain image paths and their corresponding labels. The original images are not duplicated or moved.



\## Final Validation Status



\- All 87,000 training images verified.

\- All 29 classes included in both splits.

\- Training and validation distributions verified.

\- No overlapping images found.

\- Dataset preparation completed successfully.



\*\*Phase 2: Dataset Collection and Preparation — Completed.\*\*

