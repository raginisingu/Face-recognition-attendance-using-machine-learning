from sklearn.neighbors import KNeighborsClassifier
import cv2
import pickle
import numpy as np
import os
import csv
import time
from datetime import datetime

# -------------------- Setup --------------------
video = cv2.VideoCapture(0)
facedetect = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

# Load saved names and face data
with open('data/names.pkl', 'rb') as w:
    LABELS = pickle.load(w)
with open('data/faces_data.pkl', 'rb') as f:
    FACES = pickle.load(f)

print('Shape of Faces matrix -->', FACES.shape)

# Train KNN
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(FACES, LABELS)

# Attendance file columns
COL_NAMES = ['NAME', 'TIME']

# Keep track of marked attendance to prevent duplicates
marked = set()

# -------------------- Main Loop --------------------
while True:
    ret, frame = video.read()
    if not ret:
        continue

    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = facedetect.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:

        # Extract face from grayscale image
        face_gray = gray[y:y+h, x:x+w]

        # Resize to match training data
        face_resized = cv2.resize(face_gray, (50, 75))

        # Flatten and reshape for KNN
        resized_img = face_resized.flatten().reshape(1, -1)

        # Predict the name
        output = knn.predict(resized_img)

        # Get current time
        ts = time.time()
        date = datetime.fromtimestamp(ts).strftime("%d-%m-%Y")
        timestamp = datetime.fromtimestamp(ts).strftime("%H:%M-%S")

        # Draw rectangle and put text
        cv2.rectangle(frame, (x, y), (x+w, y+h), (50, 50, 255), 2)
        cv2.rectangle(frame, (x, y-40), (x+w, y), (50, 50, 255), -1)
        cv2.putText(frame, str(output[0]), (x, y-10),
                    cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 1)

        # Prepare attendance
        attendance = [str(output[0]), str(timestamp)]

        # Mark attendance only once per session
        if output[0] not in marked:
            marked.add(output[0])
            file_path = f"Attendance/Attendance_{date}.csv"
            os.makedirs("Attendance", exist_ok=True)
            if os.path.exists(file_path):
                with open(file_path, "a", newline="") as csvfile:
                    writer = csv.writer(csvfile)
                    writer.writerow(attendance)
            else:
                with open(file_path, "w", newline="") as csvfile:
                    writer = csv.writer(csvfile)
                    writer.writerow(COL_NAMES)
                    writer.writerow(attendance)

    # Display the video feed
    cv2.imshow("Face Attendance", frame)

    # Press 'q' to quit
    k = cv2.waitKey(1)
    if k == ord('q'):
        break

# Release resources
video.release()
cv2.destroyAllWindows()
