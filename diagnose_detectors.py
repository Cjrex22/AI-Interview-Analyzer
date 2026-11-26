"""
A1 Diagnostic Script: Compare Haar, OpenCV YuNet, and MediaPipe FaceLandmarker
on frames in debug_frames/ (or generated backlit/tilted/occluded test frames if empty).
"""

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import glob
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEBUG_DIR = os.path.join(BASE_DIR, "debug_frames")
LANDMARKER_PATH = os.path.join(BASE_DIR, "models", "face_landmarker.task")
YUNET_PATH = os.path.join(BASE_DIR, "models", "face_detection_yunet_2023mar.onnx")


def make_diagnostic_frames(out_dir: str) -> list[str]:
    """Generate synthetic diagnostic frames matching the reported real-world conditions."""
    os.makedirs(out_dir, exist_ok=True)
    w, h = 640, 360

    def draw_face(canvas, cx, cy, scale=1.0, skin=(175, 148, 130), tilt_deg=0.0, forehead_hair=False, pitch_down=False):
        layer = np.zeros_like(canvas)
        mask = np.zeros((h, w), dtype=np.uint8)
        rx, ry = int(58 * scale), int(78 * scale)
        cv2.ellipse(layer, (cx, cy), (rx, ry), 0, 0, 360, skin, -1)
        cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)
        eye_y = cy - int((8 if pitch_down else 16) * scale)
        eye_dx = int(22 * scale)
        cv2.ellipse(layer, (cx - eye_dx, eye_y), (int(11 * scale), int(6 * scale)), 0, 0, 360, (240, 240, 240), -1)
        cv2.ellipse(layer, (cx + eye_dx, eye_y), (int(11 * scale), int(6 * scale)), 0, 0, 360, (240, 240, 240), -1)
        cv2.circle(layer, (cx - eye_dx, eye_y), max(3, int(5 * scale)), (35, 30, 28), -1)
        cv2.circle(layer, (cx + eye_dx, eye_y), max(3, int(5 * scale)), (35, 30, 28), -1)
        # Brows
        cv2.line(layer, (cx - eye_dx - 10, eye_y - 11), (cx - eye_dx + 10, eye_y - 12), (40, 32, 28), 3)
        cv2.line(layer, (cx + eye_dx - 10, eye_y - 12), (cx + eye_dx + 10, eye_y - 11), (40, 32, 28), 3)
        # Nose & mouth
        nose_y = cy + int((14 if pitch_down else 6) * scale)
        cv2.line(layer, (cx, eye_y + 4), (cx - 4, nose_y), (110, 90, 78), 2)
        mouth_y = cy + int((38 if pitch_down else 32) * scale)
        cv2.ellipse(layer, (cx, mouth_y), (int(18 * scale), int(5 * scale)), 0, 0, 180, (95, 65, 65), 2)
        if forehead_hair:
            cv2.ellipse(layer, (cx, cy - int(55 * scale)), (rx, int(35 * scale)), 0, 0, 360, (32, 28, 25), -1)
        if tilt_deg != 0.0:
            M = cv2.getRotationMatrix2D((cx, cy), tilt_deg, 1.0)
            layer = cv2.warpAffine(layer, M, (w, h))
            mask = cv2.warpAffine(mask, M, (w, h))
        idx = mask > 0
        canvas[idx] = layer[idx]
        return canvas

    specs = []
    # 1. Normal evenly lit frontal
    f1 = np.full((h, w, 3), 75, dtype=np.uint8)
    draw_face(f1, 320, 180)
    specs.append(("diag_01_normal_frontal.png", f1))

    # 2. Strong window backlight behind dark foreground face + hair + pitched down
    f2 = np.full((h, w, 3), 240, dtype=np.uint8)  # bright window
    cv2.rectangle(f2, (0, 220), (w, h), (45, 45, 45), -1)
    draw_face(f2, 320, 195, skin=(68, 56, 50), tilt_deg=12.0, forehead_hair=True, pitch_down=True)
    specs.append(("diag_02_backlit_tilted_hair.png", f2))

    # 3. Very dark low light
    f3 = np.full((h, w, 3), 18, dtype=np.uint8)
    draw_face(f3, 320, 180, skin=(52, 44, 38))
    specs.append(("diag_03_low_light.png", f3))

    # 4. Head tilted 22 deg + off-center
    f4 = np.full((h, w, 3), 90, dtype=np.uint8)
    draw_face(f4, 210, 190, tilt_deg=22.0, forehead_hair=True)
    specs.append(("diag_04_tilted_22deg.png", f4))

    paths = []
    for name, img in specs:
        p = os.path.join(out_dir, name)
        cv2.imwrite(p, img)
        paths.append(p)
    return paths


def main():
    paths = sorted(glob.glob(os.path.join(DEBUG_DIR, "*.png")) + glob.glob(os.path.join(DEBUG_DIR, "*.jpg")))
    generated = False
    if not paths:
        paths = make_diagnostic_frames(DEBUG_DIR)
        generated = True

    haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    yunet = cv2.FaceDetectorYN.create(YUNET_PATH, "", (640, 360), score_threshold=0.55)
    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=LANDMARKER_PATH),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.35,
        min_face_presence_confidence=0.35,
        min_tracking_confidence=0.35,
    )
    landmarker = vision.FaceLandmarker.create_from_options(options)

    if generated:
        print("(No user webcam captures in debug_frames/; using generated diagnostic frames)")
    print(f"{'Frame':<32} | {'Brightness':>10} | {'Haar':<12} | {'YuNet':<14} | {'MediaPipe':<16}")
    print("-" * 96)

    for p in paths:
        img = cv2.imread(p)
        if img is None:
            continue
        h, w = img.shape[:2]
        if w != 640:
            new_h = max(1, int(round(h * (640 / w))))
            img = cv2.resize(img, (640, new_h))
            h, w = img.shape[:2]

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mean_b = float(np.mean(gray))

        # Haar (matching existing app baseline)
        small = cv2.resize(gray, (320, max(1, h // 2)))
        h_faces = haar.detectMultiScale(small, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
        haar_res = f"FOUND ({len(h_faces)})" if len(h_faces) > 0 else "MISS"

        # YuNet (on raw & CLAHE)
        yunet.setInputSize((w, h))
        _, y_faces = yunet.detect(img)
        if y_faces is not None and len(y_faces) > 0:
            yunet_res = f"FOUND ({y_faces[0][-1]:.2f})"
        else:
            yunet_res = "MISS"

        # MediaPipe FaceLandmarker (on CLAHE-preprocessed RGB)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        cl_img = cv2.cvtColor(cv2.merge([clahe.apply(l_ch), a_ch, b_ch]), cv2.COLOR_LAB2BGR)
        rgb = cv2.cvtColor(cl_img, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        mp_out = landmarker.detect(mp_img)
        mp_res = f"FOUND ({len(mp_out.face_landmarks[0])} pts)" if mp_out.face_landmarks else "MISS"

        print(f"{os.path.basename(p):<32} | {mean_b:>10.1f} | {haar_res:<12} | {yunet_res:<14} | {mp_res:<16}")

    landmarker.close()


if __name__ == "__main__":
    main()
