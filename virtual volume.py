import cv2
import mediapipe as mp
import numpy as np
from pycaw.pycaw import AudioUtilities

# --- Updated Pycaw System Audio Setup ---
device = AudioUtilities.GetSpeakers()
volume = device.EndpointVolume

# Get current system volume range (dB)
vol_range = volume.GetVolumeRange()
min_vol = vol_range[0]  # Typically -65.25 dB
max_vol = vol_range[1]  # Typically 0.0 dB

# --- Camera & MediaPipe Setup ---
cam_w, cam_h = 640, 480
cap = cv2.VideoCapture(0)
cap.set(3, cam_w)
cap.set(4, cam_h)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

vol_bar = 400
vol_perc = 0

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # Flip horizontally for mirrored view
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            landmarks = hand_landmarks.landmark
            
            # Thumb tip (4) and Index tip (8)
            thumb_tip = landmarks[4]
            index_tip = landmarks[8]

            # Convert to pixel coordinates
            tx, ty = int(thumb_tip.x * cam_w), int(thumb_tip.y * cam_h)
            ix, iy = int(index_tip.x * cam_w), int(index_tip.y * cam_h)
            cx, cy = (tx + ix) // 2, (ty + iy) // 2

            # Visual cues on fingers
            cv2.circle(frame, (tx, ty), 10, (255, 0, 255), cv2.FILLED)
            cv2.circle(frame, (ix, iy), 10, (255, 0, 255), cv2.FILLED)
            cv2.line(frame, (tx, ty), (ix, iy), (255, 0, 255), 3)
            cv2.circle(frame, (cx, cy), 8, (255, 0, 255), cv2.FILLED)

            # Euclidean distance between thumb and index
            distance = np.hypot(ix - tx, iy - ty)

            # Map distance to volume decibels, visual volume bar, and percentage
            vol = np.interp(distance, [20, 200], [min_vol, max_vol])
            vol_bar = np.interp(distance, [20, 200], [400, 150])
            vol_perc = np.interp(distance, [20, 200], [0, 100])

            # Update system volume
            volume.SetMasterVolumeLevel(vol, None)

            # Highlight center when pinched tight
            if distance < 20:
                cv2.circle(frame, (cx, cy), 10, (0, 255, 0), cv2.FILLED)

    # --- On-Screen UI Visuals ---
    cv2.rectangle(frame, (50, 150), (85, 400), (255, 255, 255), 3)
    cv2.rectangle(frame, (50, int(vol_bar)), (85, 400), (0, 255, 0), cv2.FILLED)
    cv2.putText(
        frame, 
        f'{int(vol_perc)} %', 
        (40, 450), 
        cv2.FONT_HERSHEY_COMPLEX, 
        1, 
        (255, 255, 255), 
        2
    )

    cv2.imshow("Virtual Volume Control", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()