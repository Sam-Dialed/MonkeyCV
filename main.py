"""
MonkeyCV - mediapipe Tasks API version (0.10.x+)

Expressions:
    - No face detected   → monkey-turned.png  (turned back)
    - Head tilted up     → monkey-thinking.png (thinking pose)
    - Mouth wide open    → monkey-smile.png    (aha! moment)
    - Default/neutral    → monkey-straight.png (straight face)
"""

import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import FaceLandmarkerOptions, FaceLandmarker
from mediapipe.tasks import python as mp_tasks

# --- Thresholds ---
MOUTH_OPEN_THRESHOLD = 0.05
TILT_UP_THRESHOLD    = 0.35   # chin.y - nose.y; larger = more tilt needed

# --- Preload monkey images ---
ASSETS = {
    "straight": cv2.imread("assets/monkey-straight.png"),
    "smile":    cv2.imread("assets/monkey-smile.png"),
    "thinking": cv2.imread("assets/monkey-thinking.png"),
    "turned":   cv2.imread("assets/monkey-turned.png"),
}
for name, img in ASSETS.items():
    if img is None:
        raise FileNotFoundError(f"Missing asset: assets/monkey-{name}.png")

DISPLAY_SIZE = (640, 480)

# --- Setup FaceLandmarker ---
base_options = mp_tasks.BaseOptions(model_asset_path="assets/face_landmarker.task")
options = FaceLandmarkerOptions(
    base_options=base_options,
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)
detector = FaceLandmarker.create_from_options(options)


# --- Setup HandLandmarker ---
hand_options = vision.HandLandmarkerOptions(
    base_options=mp_tasks.BaseOptions(model_asset_path="assets/hand_landmarker.task"),
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)
hand_detector = vision.HandLandmarker.create_from_options(hand_options)


# --- Heuristics ---

def is_mouth_open(landmarks):
    top_lip    = landmarks[13]
    bottom_lip = landmarks[14]
    return abs(top_lip.y - bottom_lip.y) > MOUTH_OPEN_THRESHOLD


def is_looking_up(landmarks):
    nose_tip = landmarks[4]
    chin     = landmarks[152]
    return (chin.y - nose_tip.y) > TILT_UP_THRESHOLD


def get_monkey(face_landmarks_list, hand_result, w, h):
    if not face_landmarks_list:
        return "turned"
    lm = face_landmarks_list[0]
    if is_finger_near_mouth(lm, hand_result.hand_landmarks, w, h):
        return "thinking"
    if is_mouth_open(lm):
        return "smile"
    return "straight"

def is_finger_near_mouth(face_lm, hand_lm, w, h, threshold=0.15):
    if not hand_lm:
        return False
    mouth = face_lm[13]
    fingertip = hand_lm[0][8]  # index finger tip
    dx = abs(mouth.x - fingertip.x)
    dy = abs(mouth.y - fingertip.y)
    return (dx**2 + dy**2) ** 0.5 < threshold


# --- Main loop ---

def main():
    cam = cv2.VideoCapture(0)

    while True:
        ret, frame = cam.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
        result = detector.detect(mp_image)
        hand_result = hand_detector.detect(mp_image)

        if result.face_landmarks:
            for lm in result.face_landmarks[0]:
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (cx, cy), 1, (0, 200, 0), -1)

        if hand_result.hand_landmarks:
            for lm in hand_result.hand_landmarks[0]:
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (cx, cy), 3, (255, 0, 0), -1)

        key = get_monkey(result.face_landmarks, hand_result, w, h)
        monkey = cv2.resize(ASSETS[key], DISPLAY_SIZE)

        cv2.imshow("MonkeyCV - Webcam", frame)
        cv2.imshow("MonkeyCV - Reaction", monkey)

        if cv2.waitKey(1) == 27:
            break

    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
