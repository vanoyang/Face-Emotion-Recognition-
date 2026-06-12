import torch
import torch.nn as nn
import cv2
import numpy as np
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt

# ==========================================================
# DEVICE
# ==========================================================
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

model = EmotionCNN().to(DEVICE)

model.load_state_dict(torch.load("emotion_model.pth", map_location=DEVICE))

model.eval()

# ==========================================================
# LABELS
# ==========================================================
labels_dict = {
    0: 'Angry',
    1: 'Disgust',
    2: 'Fear',
    3: 'Happy',
    4: 'Neutral',
    5: 'Sad',
    6: 'Surprise'
}

# ==========================================================
# TRANSFORM
# ==========================================================
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# ==========================================================
# FACE DETECTOR
# ==========================================================
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ==========================================================
# IMAGE PATH
# ==========================================================
IMAGE_PATH ="Path"   # change to your picture

# ==========================================================
# LOAD IMAGE
# ==========================================================
image = cv2.imread(IMAGE_PATH)

if image is None:
    print("Image not found.")
    exit()

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

faces = face_cascade.detectMultiScale(gray, 1.3, 5)

# ==========================================================
# PREDICT ON EACH FACE
# ==========================================================
for (x, y, w, h) in faces:

    face = gray[y:y+h, x:x+w]
    face = cv2.resize(face, (48, 48))
    face = face.astype(np.float32) / 255.0

    face = transform(face).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(face)
        probs = torch.softmax(output, dim=1)
        pred = torch.argmax(probs, dim=1).item()
        confidence = probs[0][pred].item() * 100

    label = labels_dict[pred]

    # Draw rectangle
    cv2.rectangle(image, (x, y), (x+w, y+h), (0, 255, 0), 2)

    # Draw label
    text = f"{label} ({confidence:.1f}%)"
    cv2.rectangle(image, (x, y-35), (x+w, y), (0, 255, 0), -1)

    cv2.putText(image, text, (x+5, y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 0, 0), 2)

# ==========================================================
# SHOW RESULT
# ==========================================================
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(10, 8))
plt.imshow(image_rgb)
plt.axis("off")
plt.title("Emotion Prediction")
plt.show()
