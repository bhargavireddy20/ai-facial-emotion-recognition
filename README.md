# AI Facial Emotion Recognition

This repository is a modernized rebuild of the original Face Classification project.

## Face Classification and Detection

Real-time face detection and emotion/gender classification using the FER2013 and IMDB datasets with a TensorFlow/Keras CNN model and OpenCV.

This project was updated and restructured for TensorFlow 2.x compatibility, improved training pipeline, and easier reproducibility.

## Model Performance

- IMDB gender classification test accuracy: ~96%
- FER2013 emotion classification test accuracy: ~66%

For more information please consult the publication.

---

## Emotion / Gender Examples

### Guided Back-prop / GradCAM Visualization

---

## Real-time Demo

<div align="center">
<img src="images/color_demo.gif" width="400px">
</div>

---

# Instructions

## Run Real-time Emotion Demo

cd src
python video_emotion_color_demo.py


## Run Real-time Guided Back-prop Demo


cd src
python image_gradcam_demo.py


## Make Inference on Single Images


cd src
python image_emotion_gender_demo.py <image_path>


Example:


python image_emotion_gender_demo.py ../images/test_image.jpg


---

# Dataset Setup

## Emotion Dataset (FER2013)

Download the FER2013 dataset from Kaggle:

https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge/data

Move the downloaded file to the `datasets` directory inside this repository.


datasets/


Extract the dataset:


tar -xzf fer2013.tar


---

# Train Emotion Classification Model

Run the training script:


cd src
python train_emotion_classifier.py


The trained models will be saved in:


trained_models/emotion_models/


---

# Gender Classification Dataset (IMDB)

Download the IMDB dataset:

https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki/

Download the **faces-only (7GB)** dataset.

Move it into the datasets folder.


datasets/


Extract the dataset:


tar -xfv imdb_crop.tar


---

# Train Gender Classification Model

Run the training script:


cd src
python train_gender_classifier.py


The trained models will be saved in:


trained_models/gender_models/


---

# Project Structure


ai-facial-emotion-recognition
│
├── datasets
│
├── images
│
├── src
│ ├── models
│ │ └── cnn.py
│ │
│ ├── utils
│ │ ├── datasets.py
│ │ ├── inference.py
│ │ ├── preprocessor.py
│ │ ├── grad_cam.py
│ │ ├── data_augmentation.py
│ │ └── visualizer.py
│ │
│ ├── video_emotion_color_demo.py
│ ├── video_emotion_gender_demo.py
│ ├── image_emotion_gender_demo.py
│ ├── image_gradcam_demo.py
│ ├── train_emotion_classifier.py
│ └── train_gender_classifier.py
│
├── trained_models
│
├── report.pdf
├── requirements.txt
└── README.md


---

# Requirements

Install required libraries:


pip install -r requirements.txt


Main libraries used:

- TensorFlow / Keras
- OpenCV
- NumPy
- Pandas
- Matplotlib
- SciPy
- ImageIO
- Pillow

---

# Emotion Classes

The emotion classifier predicts the following classes:

- Angry
- Disgust
- Fear
- Happy
- Sad
- Surprise
- Neutral