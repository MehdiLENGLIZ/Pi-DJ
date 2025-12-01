import cv2
import mediapipe as mp
import numpy as np
import os

NIRCMD = "nircmd.exe"

# EMA smoothing settings
alpha = 0.2  # smoothing factor: between 0 (max smoothing) and 1 (no smoothing)

smoothed_vol = None  # stores last smoothed volume %


def set_system_volume(percent: float):
    percent = max(0.0, min(100.0, percent))
    vol = int(percent / 100.0 * 65535)
    os.system(f"{NIRCMD} setsysvolume {vol}")


# Setup MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

calib_min = None
calib_max = None

with mp_hands.Hands(
    max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.7
) as hands:
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        if results.multi_hand_landmarks:
            lm = results.multi_hand_landmarks[0]
            pts = [(int(p.x * w), int(p.y * h)) for p in lm.landmark]

            thumb = np.array(pts[4])
            index = np.array(pts[8])
            dist = np.linalg.norm(thumb - index)

            # Calibrate min/max distances
            if calib_min is None or dist < calib_min:
                calib_min = dist
            if calib_max is None or dist > calib_max:
                calib_max = dist

            if calib_min != calib_max:
                raw_vol = np.interp(dist, [calib_min, calib_max], [0, 100])

                # Apply exponential smoothing
                if smoothed_vol is None:
                    smoothed_vol = raw_vol
                else:
                    smoothed_vol = alpha * raw_vol + (1 - alpha) * smoothed_vol

                set_system_volume(smoothed_vol)

                cv2.putText(
                    frame,
                    f"Vol: {smoothed_vol:.0f}%",
                    (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2,
                )

            mp_drawing.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)

        cv2.imshow("Hand Volume Control (smoothed)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()