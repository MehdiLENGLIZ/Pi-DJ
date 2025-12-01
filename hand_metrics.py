import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

# For debugging / calibration: we will track min/max distances we see
calib_thumb_index_min = None
calib_thumb_index_max = None

calib_open_min = None
calib_open_max = None

with mp_hands.Hands(
    max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.7
) as hands:

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w, _ = frame.shape

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)

        volume_percent = None
        openness_norm = None

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]

            # Convert landmarks to pixel coords
            pts = []
            for lm in hand_landmarks.landmark:
                px, py = int(lm.x * w), int(lm.y * h)
                pts.append((px, py))

            # Landmarks indices per MediaPipe:
            # 4 = thumb tip, 8 = index tip, 0 = wrist, 12=middle tip, 16=ring tip, 20=pinky tip
            thumb_tip = np.array(pts[4])
            index_tip = np.array(pts[8])
            wrist = np.array(pts[0])

            # 1) thumb-index distance
            thumb_index_dist = np.linalg.norm(thumb_tip - index_tip)

            # Update calibration (you'll move your hand for a few seconds)
            if (
                calib_thumb_index_min is None
                or thumb_index_dist < calib_thumb_index_min
            ):
                calib_thumb_index_min = thumb_index_dist
            if (
                calib_thumb_index_max is None
                or thumb_index_dist > calib_thumb_index_max
            ):
                calib_thumb_index_max = thumb_index_dist

            # Avoid division by zero
            if calib_thumb_index_max and calib_thumb_index_max != calib_thumb_index_min:
                volume_percent = np.interp(
                    thumb_index_dist,
                    [calib_thumb_index_min, calib_thumb_index_max],
                    [0, 100],
                )
                volume_percent = np.clip(volume_percent, 0, 100)

            # 2) Openness: average distance wrist -> all fingertips
            tip_indices = [4, 8, 12, 16, 20]
            dists = [np.linalg.norm(np.array(pts[i]) - wrist) for i in tip_indices]
            mean_dist = float(np.mean(dists))

            if calib_open_min is None or mean_dist < calib_open_min:
                calib_open_min = mean_dist
            if calib_open_max is None or mean_dist > calib_open_max:
                calib_open_max = mean_dist

            if calib_open_max and calib_open_max != calib_open_min:
                openness_norm = np.interp(
                    mean_dist, [calib_open_min, calib_open_max], [0.0, 1.0]
                )
                openness_norm = float(np.clip(openness_norm, 0.0, 1.0))

            # Draw hand + tips
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            cv2.circle(frame, tuple(thumb_tip.astype(int)), 10, (0, 255, 0), -1)
            cv2.circle(frame, tuple(index_tip.astype(int)), 10, (0, 0, 255), -1)

        # Display text overlays
        if volume_percent is not None:
            cv2.putText(
                frame,
                f"Volume: {volume_percent:.1f}%",
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )

        if openness_norm is not None:
            cv2.putText(
                frame,
                f"Openness: {openness_norm:.2f}",
                (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 0, 0),
                2,
            )

        cv2.imshow("Hand Metrics - q to quit", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()

print("Final calibration values:")
print("thumb-index min/max:", calib_thumb_index_min, calib_thumb_index_max)
print("open min/max:", calib_open_min, calib_open_max)
