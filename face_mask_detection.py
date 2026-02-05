# Face Mask Detection using CNN, TensorFlow, and OpenCV

import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

# -----------------------------
# 1. Load and Preprocess Dataset
# -----------------------------

data = []
labels = []

dataset_path = "dataset"  
# dataset/
#   with_mask/
#   without_mask/

categories = ["with_mask", "without_mask"]

for category in categories:
    path = os.path.join(dataset_path, category)
    label = categories.index(category)

    for img_name in os.listdir(path):
        img_path = os.path.join(path, img_name)
        img = cv2.imread(img_path)
        img = cv2.resize(img, (128, 128))
        data.append(img)
        labels.append(label)

data = np.array(data) / 255.0
labels = to_categorical(labels, 2)

X_train, X_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2, random_state=42
)

# -----------------------------
# 2. Build CNN Model
# -----------------------------

model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(128,128,3)),
    MaxPooling2D((2,2)),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D((2,2)),

    Flatten(),
    Dense(128, activation='relu'),
    Dense(2, activation='softmax')
])

# -----------------------------
# 3. Compile and Train Model
# -----------------------------

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.fit(
    X_train, y_train,
    epochs=5,
    batch_size=32,
    validation_data=(X_test, y_test)
)

# Save model
model.save("mask_detector.model")

# -----------------------------
# 4. Real-Time Detection using OpenCV
# -----------------------------

face_classifier = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

model = tf.keras.models.load_model("mask_detector.model")
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_classifier.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]
        face = cv2.resize(face, (128,128))
        face = face / 255.0
        face = face.reshape(1,128,128,3)

        prediction = model.predict(face)
        label = np.argmax(prediction)

        if label == 0:
            text = "Mask"
            color = (0,255,0)
        else:
            text = "No Mask"
            color = (0,0,255)

        cv2.rectangle(frame, (x,y), (x+w,y+h), color, 2)
        cv2.putText(frame, text, (x,y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    cv2.imshow("Face Mask Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
