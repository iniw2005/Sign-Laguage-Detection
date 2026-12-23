import cv2
import mediapipe as mp
import pyttsx3

# Initialize Text-to-Speech
engine = pyttsx3.init()

# MediaPipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Webcam
cap = cv2.VideoCapture(0)

# Finger tip IDs
tip_ids = [4, 8, 12, 16, 20]

def count_fingers(hand_landmarks):
    fingers = []

    # Thumb
    if hand_landmarks.landmark[tip_ids[0]].x > hand_landmarks.landmark[tip_ids[0] - 1].x:
        fingers.append(1)
    else:
        fingers.append(0)

    # Other fingers
    for i in range(1, 5):
        if hand_landmarks.landmark[tip_ids[i]].y < hand_landmarks.landmark[tip_ids[i] - 2].y:
            fingers.append(1)
        else:
            fingers.append(0)

    return fingers

def detect_gesture(fingers):
    if fingers == [0,1,0,0,0]:
        return "ONE"
    elif fingers == [0,1,1,0,0]:
        return "TWO"
    elif fingers == [0,1,1,1,0]:
        return "THREE"
    elif fingers == [0,1,1,1,1]:
        return "FOUR"
    elif fingers == [1,1,1,1,1]:
        return "STOP"
    elif fingers == [1,0,0,0,0]:
        return "YES"
    else:
        return "UNKNOWN"

prev_text = ""

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    text = "No Hand"

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            fingers = count_fingers(hand_landmarks)
            text = detect_gesture(fingers)

            # Speak only when gesture changes
            if text != prev_text:
                engine.say(text)
                engine.runAndWait()
                prev_text = text

    # Display text
    cv2.putText(img, text, (50, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 2,
                (0, 255, 0), 3)

    cv2.imshow("Sign Language Recognition", img)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()