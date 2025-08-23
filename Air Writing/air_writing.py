import cv2
import mediapipe as mp
import numpy as np
import time
import datetime

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Capture
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Webcam not accessible.")
    exit()

# Canvas
canvas = np.zeros((480, 640, 3), dtype=np.uint8)
prev_point = None

# Brush params
brush_color = (0, 0, 255)
brush_size = 5
fade_factor = 0.95  # For fading trails

# UI
cv2.namedWindow('Settings')
cv2.createTrackbar('R', 'Settings', 0, 255, lambda x: None)
cv2.createTrackbar('G', 'Settings', 0, 255, lambda x: None)
cv2.createTrackbar('B', 'Settings', 255, 255, lambda x: None)
cv2.createTrackbar('Brush Size', 'Settings', 5, 50, lambda x: None)

# FPS calculation
prev_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # Fade the canvas
    canvas = cv2.addWeighted(canvas, fade_factor, np.zeros_like(canvas), 0, 0)

    # Get brush color and size from trackbars
    r = cv2.getTrackbarPos('R', 'Settings')
    g = cv2.getTrackbarPos('G', 'Settings')
    b = cv2.getTrackbarPos('B', 'Settings')
    brush_color = (b, g, r)
    brush_size = cv2.getTrackbarPos('Brush Size', 'Settings')

    # Process hand
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    gesture = "None"
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            x_tip = int(hand_landmarks.landmark[8].x * w)
            y_tip = int(hand_landmarks.landmark[8].y * h)
            index_point = (x_tip, y_tip)

            x_thumb = int(hand_landmarks.landmark[4].x * w)
            y_thumb = int(hand_landmarks.landmark[4].y * h)
            distance = int(np.hypot(x_tip - x_thumb, y_tip - y_thumb))

            # Gesture detection
            fingers_up = [
                hand_landmarks.landmark[8].y < hand_landmarks.landmark[6].y,   # index
                hand_landmarks.landmark[12].y < hand_landmarks.landmark[10].y, # middle
            ]
            if all(fingers_up):
                gesture = "Pause"
            elif distance > 100:
                gesture = "Clear"
                canvas[:] = 0
                prev_point = None
            elif fingers_up == [True, True]:
                gesture = "Change Color"
                cv2.setTrackbarPos('R', 'Settings', np.random.randint(0,255))
                cv2.setTrackbarPos('G', 'Settings', np.random.randint(0,255))
                cv2.setTrackbarPos('B', 'Settings', np.random.randint(0,255))

            # Drawing logic: always update prev_point, but only draw if not paused
            if prev_point and gesture != "Pause":
                cv2.line(canvas, prev_point, index_point, brush_color, brush_size)
            prev_point = index_point  # update every frame when finger detected

    else:
        prev_point = None  # reset if hand lost

    # FPS
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if prev_time else 0
    prev_time = curr_time

    # Combine
    frame_out = cv2.add(frame, canvas)

    # HUD
    cv2.rectangle(frame_out, (0,0), (640,40), (0,0,0), -1)
    cv2.putText(frame_out, f"Gesture: {gesture} | Color: {brush_color} | Brush: {brush_size} | FPS: {int(fps)}", (10,25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

    cv2.imshow("Air Writing Ultimate", frame_out)

    key = cv2.waitKey(1) & 0xFF
    if key == 27: break  # ESC to exit
    elif key == ord('s'):
        timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"drawing_{timestamp}.png"
        cv2.imwrite(filename, canvas)
        print(f"Drawing saved as {filename}")

cap.release()
cv2.destroyAllWindows()
