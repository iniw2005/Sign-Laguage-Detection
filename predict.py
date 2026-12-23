import cv2
import numpy as np
import time
import joblib
import os

# Check if model exists
if not os.path.exists("model/sign_model.pkl"):
    print("Error: Model not found! Please run train.py first.")
    print("Command: python train.py")
    exit(1)

model = joblib.load("model/sign_model.pkl")
model.n_jobs = 1
labels = joblib.load("model/labels.pkl")

cap = cv2.VideoCapture(0)

sentence = ""
prev_char = ""
last_time = time.time()
cooldown = 2.0

lower_skin = np.array([0, 20, 70], dtype=np.uint8)
upper_skin = np.array([20, 255, 255], dtype=np.uint8)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower_skin, upper_skin)

    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    letter_display = "Letter: "
    hand_detected = False

    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)
        x, y, w, h = cv2.boundingRect(largest_contour)

        if w > 100 and h > 100 and area > 8000:
            hand_detected = True

            roi = frame[y:y+h, x:x+w]
            roi = cv2.resize(roi, (64, 64))
            roi = roi.astype('float32') / 255.0
            roi_flat = roi.flatten().reshape(1, -1)

            pred = model.predict(roi_flat)
            char = labels[int(pred[0])]
            letter_display = f"Letter: {char}"

            current_time = time.time()
            if char == prev_char and (current_time - last_time) > cooldown:
                sentence += char
                last_time = current_time
            elif char != prev_char:
                last_time = current_time

            prev_char = char

            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

    if not hand_detected:
        prev_char = ""
        last_time = time.time()

    cv2.putText(frame, letter_display, (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f"Word: {sentence}", (10, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    cv2.imshow("Sign Language Detection", frame)

    key = cv2.waitKey(80)

    if key == 27:
        break
    elif key == ord('c'):
        sentence = ""

cap.release()
cv2.destroyAllWindows()