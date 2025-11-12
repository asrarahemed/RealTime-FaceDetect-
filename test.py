import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model



# --- Load the Haar Cascade for face detection ---
cascade_path = r'C:\Users\DELL\Desktop\face reconnigation\haarcascade_frontalface_default.xml'
if not os.path.exists(cascade_path):
    raise FileNotFoundError(f"Haar cascade file not found: {cascade_path}")

facedetect = cv2.CascadeClassifier(cascade_path)
if facedetect.empty():
    raise IOError("Failed to load Haar cascade XML file.")

# --- Load your trained Keras model (.h5 file) ---
model_path = r'C:\Users\DELL\Desktop\face reconnigation\keras_model.h5'
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model file not found: {model_path}")

model = load_model(model_path)

# --- Start the webcam ---
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("❌ Cannot access the webcam. Check if another app is using it.")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

font = cv2.FONT_HERSHEY_COMPLEX

# --- Function to map class index to name ---
def get_className(classNo):
    if classNo == 0:
        return "asrar"
    elif classNo == 1:
        return "alfiya"
    else:
        return "Unknown"

# --- Main loop ---
while True:
    success, imgOriginal = cap.read()
    if not success:
        print("❌ Failed to capture image from camera.")
        break

    gray = cv2.cvtColor(imgOriginal, cv2.COLOR_BGR2GRAY)
    faces = facedetect.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    for (x, y, w, h) in faces:
        crop_img = imgOriginal[y:y+h, x:x+w]
        img = cv2.resize(crop_img, (224, 224))
        img = img.astype('float32') / 255.0
        img = np.expand_dims(img, axis=0)

        prediction = model.predict(img, verbose=0)
        classIndex = np.argmax(prediction)
        probabilityValue = np.max(prediction)

        label = f"{get_className(classIndex)} ({round(probabilityValue * 100, 2)}%)"
        cv2.rectangle(imgOriginal, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.rectangle(imgOriginal, (x, y - 35), (x + w, y), (0, 255, 0), -1)
        cv2.putText(imgOriginal, label, (x + 5, y - 10), font, 0.6, (0, 0, 0), 2)

    cv2.imshow("Result", imgOriginal)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
