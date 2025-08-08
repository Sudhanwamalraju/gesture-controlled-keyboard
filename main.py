import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TensorFlow logging

import logging
logging.getLogger('absl').setLevel(logging.ERROR)

import cv2
import mediapipe as mp
import time
import numpy as np
import pyautogui

# Set this to True to use pyautogui
USE_PYAUTOGUI = True

# Define key mappings
UP_KEY = 'up'
DOWN_KEY = 'down'
LEFT_KEY = 'left'
RIGHT_KEY = 'right'

# To track pressed keys
current_key_pressed = set()

def press_key(key_name):
    if USE_PYAUTOGUI:
        pyautogui.keyDown(key_name)

def release_key(key_name):
    if USE_PYAUTOGUI:
        pyautogui.keyUp(key_name)

# Finger tip landmark indexes
tipIds = [4, 8, 12, 16, 20]

# Setup MediaPipe
mp_draw = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

video = cv2.VideoCapture(0)
time.sleep(2.0)

# FPS tracking (optional)
pTime = 0

def fingers_up(lmList):
    fingers = []

    # Thumb
    fingers.append(1 if lmList[4][1] > lmList[3][1] else 0)

    # Other fingers
    for id in range(1, 5):
        fingers.append(1 if lmList[tipIds[id]][2] < lmList[tipIds[id] - 2][2] else 0)

    return fingers

with mp_hands.Hands(min_detection_confidence=0.5,
                    min_tracking_confidence=0.5,
                    model_complexity=1) as hands:
    try:
        while True:
            ret, image = video.read()
            if not ret:
                continue

            image = cv2.flip(image, 1)
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = hands.process(image_rgb)

            current_keys = set()

            if results.multi_hand_landmarks and results.multi_handedness:
                for hand_landmark, hand_handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                    label = hand_handedness.classification[0].label
                    lmList = []
                    h, w, c = image.shape

                    for id, lm in enumerate(hand_landmark.landmark):
                        cx, cy = int(lm.x * w), int(lm.y * h)
                        lmList.append([id, cx, cy])

                    mp_draw.draw_landmarks(image, hand_landmark, mp_hands.HAND_CONNECTIONS)

                    fingers = fingers_up(lmList)
                    total_fingers = fingers.count(1)

                    # Updated control logic
                    if total_fingers == 0:  # Fist (0 fingers)
                        cv2.putText(image, "DOWN", (400, 375), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 0, 0), 5)
                        current_keys.add(DOWN_KEY)
                    elif total_fingers == 1:  # One Finger (Index)
                        cv2.putText(image, "UP", (400, 375), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 0), 5)
                        current_keys.add(UP_KEY)
                    elif total_fingers == 4 and label == "Right":  # Right Hand Open (4 fingers)
                        cv2.putText(image, "RIGHT", (400, 375), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 5)
                        current_keys.add(RIGHT_KEY)
                    elif total_fingers == 5 and label == "Left":  # Left Hand Open (5 fingers)
                        cv2.putText(image, "LEFT", (400, 375), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 5)
                        current_keys.add(LEFT_KEY)

            # Handle key press and release
            for key in current_keys:
                if key not in current_key_pressed:
                    press_key(key)
                    current_key_pressed.add(key)

            for key in list(current_key_pressed):
                if key not in current_keys:
                    release_key(key)
                    current_key_pressed.remove(key)

            # Optional: FPS display
            cTime = time.time()
            fps = 1 / (cTime - pTime) if cTime != pTime else 0
            pTime = cTime
            cv2.putText(image, f'FPS: {int(fps)}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

            cv2.imshow("Hand Gesture Control", image)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        # Release any pressed keys on exit
        for key in current_key_pressed:
            release_key(key)
        video.release()
        cv2.destroyAllWindows()
