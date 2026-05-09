# MonkeyCV 🐒

Tracks your facial expressions and translates them to iconic monke memes. Embrace Monke 🐒

---

## Requirements

- Python 3.12
- Webcam

## Setup

```bash
git clone https://github.com/Sam-Dialed/MonkeyCV
cd MonkeyCV
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download the mediapipe models into `assets/`:
```bash
wget -O assets/face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
wget -O assets/hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

```bash
python main.py
```

Press `ESC` to quit.

---

## Project Structure

```
MonkeyCV/
├── assets/
│   ├── monkey-straight.png     # neutral/default
│   ├── monkey-smile.png        # mouth wide open
│   ├── monkey-thinking.png     # index finger near mouth
│   ├── monkey-turned.png       # no face detected
│   ├── face_landmarker.task    # mediapipe face model (downloaded)
│   └── hand_landmarker.task    # mediapipe hand model (downloaded)
├── main.py
├── requirements.txt
└── .gitignore
```

---

## How It Works

Each frame from the webcam is passed through two mediapipe models — a face landmarker (478 landmarks) and a hand landmarker (21 landmarks). No ML training involved; the models are pre-trained. Expression detection is done with simple geometry on landmark positions.

| Expression | Trigger | Landmarks Used |
|---|---|---|
| Turned | No face detected | — |
| Thinking | Index fingertip close to mouth | Face 13, Hand 8 |
| Smile/Aha | Mouth wide open | Face 13, 14 |
| Straight | Default/fallback | — |

---

## Tuning the Heuristics

All thresholds are at the top of `main.py`. Landmarks use normalized coordinates (0.0 to 1.0 relative to frame size).

### Mouth open (`MOUTH_OPEN_THRESHOLD`)
```python
MOUTH_OPEN_THRESHOLD = 0.05
```
Measures the vertical distance between landmark 13 (top lip) and 14 (bottom lip).
- Closed mouth ≈ 0.001–0.003
- Open mouth ≈ 0.06–0.12
- **Increase** if smile triggers too easily
- **Decrease** if you need to open wide before it triggers

### Finger near mouth (`threshold` in `is_finger_near_mouth`)
```python
def is_finger_near_mouth(face_lm, hand_lm, w, h, threshold=0.15):
```
Measures straight-line distance between index fingertip (hand landmark 8) and top lip (face landmark 13) in normalized space.
- **Increase** (e.g. `0.20`) if thinking is hard to trigger
- **Decrease** (e.g. `0.08`) if it triggers when your hand is just near your face

### To debug your own values
Add this inside the `while` loop after `result = face_detector.detect(mp_image)`:
```python
if result.face_landmarks:
    lm = result.face_landmarks[0]
    top_lip = lm[13]
    bot_lip = lm[14]
    print(f"mouth: {abs(top_lip.y - bot_lip.y):.3f}")
```
Watch the printed values, then set your threshold between the closed and open ranges.

---

## Dependencies

- [OpenCV](https://opencv.org/)
- [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/guide)

---

## Inspired By

- [MeowCV](https://github.com/reinesana/MeowCV) by reinesana
