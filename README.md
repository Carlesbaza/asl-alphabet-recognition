# ASL Alphabet Recognition with Deep Learning

Image classifier that recognizes the American Sign Language (ASL) alphabet
from photos of a hand (29 classes: A–Z, space, delete, nothing).

Co-developed with a classmate as a project for CS476 Machine Learning at Adrian College.
Presented at the 2026 Machine Learning Conference, Eastern Michigan University.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Carlesbaza/asl-alphabet-recognition/blob/main/ASL_Alphabet_Deep_Learning.ipynb)

## What we did
- Explored the dataset (~87,000 images from Kaggle) and found that many images
  are almost identical video frames.
- Built a "block split" so near-duplicate images don't leak between the train
  and test sets, and measured how much a normal random split inflates accuracy.
- Trained and compared two models:
  - A custom CNN built from scratch
  - MobileNetV2 with transfer learning and fine-tuning
- Evaluated with accuracy, precision, recall, F1, ROC-AUC, confusion matrices
  and Grad-CAM to see which parts of the image the model uses.

## Results
Best model: **MobileNetV2 (transfer learning)**, test accuracy **89.6%**,
macro F1 **0.89** on 14,500 test images.

## Tech
Python, TensorFlow/Keras, scikit-learn, pandas, NumPy, Matplotlib

## How to run
Open the notebook in Google Colab (GPU recommended). The dataset downloads
automatically with `kagglehub`.
