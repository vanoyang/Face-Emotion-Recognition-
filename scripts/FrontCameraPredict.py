import torch
import torch.nn as nn
import cv2
import numpy as np
from torchvision import transforms

# ==========================================================
# DEVICE
# ==========================================================
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

model = EmotionCNN().to(DEVICE)

model.load_state_dict(torch.load("emotion_model.pth", map_location=DEVICE))

model.eval()

# Labels
labels_dict = {
    0: 'Angry',
    1: 'Disgust',
    2: 'Fear',
    3: 'Happy',
    4: 'Neutral',
    5: 'Sad',
    6: 'Surprise'
}

# Transform
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# Haar Cascade
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:

        face = gray[y:y+h, x:x+w]

        # preprocess
        face = cv2.resize(face, (48, 48))
        face = face.astype(np.float32) / 255.0

        face = transform(face).unsqueeze(0).to(DEVICE)

        # prediction
        with torch.no_grad():
            output = model(face)
            probs = torch.softmax(output, dim=1)
            pred = torch.argmax(probs, dim=1).item()

        label = labels_dict[pred]

        # draw box
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        cv2.rectangle(frame, (x, y-35), (x+w, y), (0, 255, 0), -1)

        cv2.putText(frame, label, (x+5, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 0, 0), 2)

    cv2.imshow("Emotion Detection - PyTorch", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()
