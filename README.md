# Face Emotion Recognition using CNN

## Overview

This project implements a Convolutional Neural Network (CNN) for facial emotion recognition. The model is trained on the FER2013 dataset and is capable of classifying facial expressions into seven emotion categories.

The system combines OpenCV Haar Cascade face detection with a custom CNN-based emotion classifier. It can be used on images, video streams, and real-time webcam input from a computer's front-facing camera.

---

## Emotion Classes

| Label | Emotion |
|---------|----------|
| 0 | Angry |
| 1 | Disgust |
| 2 | Fear |
| 3 | Happy |
| 4 | Neutral |
| 5 | Sad |
| 6 | Surprise |

---

## Dataset

The model was trained on the FER2013 facial expression dataset from Kaggle.

Dataset characteristics:

- Grayscale facial images
- Image size: 48 × 48 pixels
- Seven emotion categories
- More than 35,000 labeled facial images
- Real-world variations in facial appearance, pose, and lighting conditions

---

## Model Architecture

The emotion classifier is a custom Convolutional Neural Network consisting of three convolutional blocks followed by fully connected layers.

### Block 1

- Conv2D (1 → 64)
- Batch Normalization
- ReLU
- Conv2D (64 → 64)
- Batch Normalization
- ReLU
- Max Pooling (2×2)

### Block 2

- Conv2D (64 → 128)
- Batch Normalization
- ReLU
- Conv2D (128 → 128)
- Batch Normalization
- ReLU
- Max Pooling (2×2)

### Block 3

- Conv2D (128 → 256)
- Batch Normalization
- ReLU
- Conv2D (256 → 256)
- Batch Normalization
- ReLU
- Max Pooling (2×2)

### Classification Head

- Flatten Layer
- Fully Connected (9216 → 512)
- ReLU
- Dropout (0.5)
- Fully Connected (512 → 7)

### Architecture Summary

```text
Input (1×48×48)
        │
        ▼
Conv64 → Conv64 → MaxPool
        │
        ▼
Conv128 → Conv128 → MaxPool
        │
        ▼
Conv256 → Conv256 → MaxPool
        │
        ▼
Flatten (9216)
        │
        ▼
FC 512
        │
        ▼
Dropout 0.5
        │
        ▼
FC 7
        │
        ▼
Emotion Prediction
```

---

## Handling Class Imbalance

The FER2013 dataset contains an uneven distribution of emotion classes. To address this issue, the model was trained using Weighted Cross Entropy Loss, which assigns higher importance to underrepresented classes and helps improve classification performance across all emotion categories.

---

## Face Detection

Before emotion classification, faces are detected using OpenCV Haar Cascade Classifiers.

Detection pipeline:

1. Detect faces in the input image or video frame.
2. Extract the detected face region.
3. Convert the face image to grayscale.
4. Resize the image to 48×48 pixels.
5. Normalize pixel values.
6. Pass the processed image through the CNN model.
7. Predict the emotion class.

---

## Real-Time Webcam Support

The system supports real-time emotion recognition using a computer's front-facing camera or any connected webcam.

### Real-Time Inference Pipeline

1. Capture frames from the webcam.
2. Detect faces using OpenCV Haar Cascade.
3. Crop the detected face region.
4. Convert to grayscale.
5. Resize to 48×48 pixels.
6. Normalize the image.
7. Run CNN inference.
8. Display the predicted emotion label on the video stream.

### Supported Input Sources

- Front-facing laptop camera
- USB webcams
- Static images
- Video files

---

## Technologies Used

- Python
- PyTorch
- OpenCV
- NumPy
- Matplotlib
- Scikit-learn

---

## Applications

- Human-Computer Interaction (HCI)
- Emotion-Aware Systems
- Educational Research
- Behavioral Analysis
- Real-Time Emotion Monitoring
- Smart User Interfaces
- AI-Assisted Learning Systems

---

## Results

The model was trained and evaluated using the FER2013 dataset. Performance improvements were achieved through:

- Deep convolutional feature extraction
- Batch normalization
- Dropout regularization
- Weighted Cross Entropy Loss for class imbalance handling
