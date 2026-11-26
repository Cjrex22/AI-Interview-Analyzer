"""
Real-world resilient face, eye-contact, and head-pose analysis for AI Interview Analyzer.
Primary: MediaPipe FaceLandmarker (Tasks API, 478 landmarks w/ iris).
Fallback 1: OpenCV YuNet (cv2.FaceDetectorYN).
Fallback 2: OpenCV Haar frontal face cascade.
"""

import logging
import os
import threading
import time
import urllib.request

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import av
import cv2
import numpy as np

logger = logging.getLogger("vision")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")

# ===========================================================================
# Vision Detection & Threshold Configuration (single source of truth)
# ===========================================================================
DETECTION_WIDTH = 640             # Downscale width for detection speed (aspect preserved)
PROCESS_EVERY_N_FRAMES = 2        # Analyze every 2nd incoming frame for smooth video
CLAHE_CLIP_LIMIT = 2.0            # LAB L-channel contrast enhancement clip limit
CLAHE_TILE_GRID = (8, 8)          # CLAHE grid size

# MediaPipe FaceLandmarker (Tasks API) confidence thresholds
MP_MIN_FACE_CONF = 0.35
MP_MIN_PRESENCE_CONF = 0.35
MP_MIN_TRACKING_CONF = 0.35

# YuNet (Fallback 1) detection score threshold
YUNET_SCORE_THRESHOLD = 0.55

# Lighting & backlight detection thresholds (0..255 luminance scale)
LOW_LIGHT_MEAN_MAX = 42.0         # Frame mean brightness below this = too dark
BACKLIT_BG_MIN = 175.0            # Bright background threshold for backlight check
BACKLIT_FACE_MAX = 95.0           # Dark foreground/face ceiling when backlit
BACKLIT_DIFF_MIN = 70.0           # Minimum (background - face) luminance delta

# Head pose tolerances in degrees (from cv2.solvePnP; negative pitch = looking down)
HEAD_YAW_MAX_DEG = 18.0           # Left/right head turn tolerance (+/- deg)
HEAD_PITCH_UP_MAX_DEG = 18.0      # Chin-up tolerance (+ deg)
HEAD_PITCH_DOWN_MIN_DEG = -12.0   # Pitch below this (- deg) counts as looking down (NOT eye contact)

# Iris gaze tolerances relative to eye socket span (0.5 = centered)
EYE_IRIS_H_TOL = 0.16             # Horizontal deviation from 0.5 center (0.34..0.66 = centered)
EYE_IRIS_V_TOL = 0.28             # Vertical deviation from 0.5 center within eyelid opening
EYE_OPEN_MIN_RATIO = 0.14         # Minimum (lid height / eye width) to avoid blink/closed misread

# Debug capture env var (DEBUG_FRAMES=1 saves 1 frame/sec to debug_frames/)
DEBUG_SAVE_INTERVAL_S = 1.0

# Model paths & download URLs
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DEBUG_FRAMES_DIR = os.path.join(BASE_DIR, "debug_frames")

LANDMARKER_MODEL_PATH = os.path.join(MODELS_DIR, "face_landmarker.task")
LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
YUNET_MODEL_PATH = os.path.join(MODELS_DIR, "face_detection_yunet_2023mar.onnx")
YUNET_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)

# MediaPipe 478-landmark indices
LEFT_EYE_CONTOUR = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE_CONTOUR = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
POSE_LANDMARK_IDS = [1, 152, 33, 263, 61, 291]

# Canonical 3D face model aligned with OpenCV camera axes (+Y down, +Z back into scene)
MODEL_3D_POINTS = np.array([
    (0.0, 0.0, 0.0),          # Nose tip (1)
    (0.0, 330.0, 65.0),       # Chin (152)
    (-225.0, -170.0, 135.0),  # Left eye outer corner (33)
    (225.0, -170.0, 135.0),   # Right eye outer corner (263)
    (-150.0, 150.0, 125.0),   # Left mouth corner (61)
    (150.0, 150.0, 125.0),    # Right mouth corner (291)
], dtype=np.float64)


def ensure_model_file(path: str, url: str, label: str) -> str | None:
    """Download a model file into models/ on first run if missing."""
    if os.path.exists(path) and os.path.getsize(path) > 1000:
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    logger.info("Downloading %s into %s (first run only)...", label, path)
    try:
        urllib.request.urlretrieve(url, path)
        logger.info("Downloaded %s successfully.", label)
        return path
    except Exception as exc:
        logger.warning("Could not download %s: %s", label, exc)
        return None


def preprocess_clahe(bgr_img: np.ndarray) -> np.ndarray:
    """Apply CLAHE on the LAB L-channel to normalize uneven lighting and backlight."""
    lab = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID)
    l_eq = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)


def measure_lighting(gray: np.ndarray, face_bbox: tuple[int, int, int, int] | None) -> tuple[bool, float, float]:
    """
    Measure frame mean brightness and face-vs-background luminance delta.
    Returns (is_low_light_or_backlit, mean_brightness, bg_face_diff).
    """
    h, w = gray.shape[:2]
    mean_b = float(np.mean(gray))

    if face_bbox is not None:
        fx, fy, fw, fh = face_bbox
        x1, y1 = max(0, fx), max(0, fy)
        x2, y2 = min(w, fx + fw), min(h, fy + fh)
        if x2 > x1 and y2 > y1:
            mask = np.zeros((h, w), dtype=bool)
            mask[y1:y2, x1:x2] = True
            face_mean = float(np.mean(gray[mask]))
            bg_pixels = gray[~mask]
            bg_mean = float(np.mean(bg_pixels)) if bg_pixels.size > 0 else mean_b
        else:
            face_mean, bg_mean = mean_b, mean_b
    else:
        # Compare central subject ROI vs outer background frame when no face detected
        cx1, cy1 = int(w * 0.30), int(h * 0.20)
        cx2, cy2 = int(w * 0.70), int(h * 0.80)
        mask = np.zeros((h, w), dtype=bool)
        mask[cy1:cy2, cx1:cx2] = True
        face_mean = float(np.mean(gray[mask]))
        bg_mean = float(np.mean(gray[~mask]))

    diff = bg_mean - face_mean
    bg_p80 = float(np.percentile(bg_pixels, 80)) if (face_bbox is not None and bg_pixels.size > 0) else float(np.percentile(gray, 80))
    backlit = (
        (bg_mean >= BACKLIT_BG_MIN and diff >= BACKLIT_DIFF_MIN and face_mean <= BACKLIT_FACE_MAX)
        or (bg_p80 >= 200.0 and (bg_p80 - face_mean) >= 95.0 and face_mean <= BACKLIT_FACE_MAX)
    )
    too_dark = mean_b < LOW_LIGHT_MEAN_MAX
    return (too_dark or backlit), mean_b, diff


def estimate_head_pose(landmarks, img_w: int, img_h: int) -> tuple[float, float, float]:
    """
    Estimate (pitch, yaw, roll) in degrees from 6 canonical MediaPipe landmarks.
    Convention: pitch < 0 = looking down, yaw < 0 = turned right, yaw > 0 = turned left.
    """
    img_2d = np.array(
        [(landmarks[idx].x * img_w, landmarks[idx].y * img_h) for idx in POSE_LANDMARK_IDS],
        dtype=np.float64,
    )
    focal = float(img_w)
    cam_mat = np.array(
        [[focal, 0.0, img_w / 2.0], [0.0, focal, img_h / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    ok, rvec, _tvec = cv2.solvePnP(
        MODEL_3D_POINTS, img_2d, cam_mat, np.zeros((4, 1)), flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not ok:
        return 0.0, 0.0, 0.0
    rmat, _ = cv2.Rodrigues(rvec)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
    # Negate X rotation so looking down yields negative pitch
    pitch = float(-angles[0])
    yaw = float(angles[1])
    roll = float(angles[2])
    return pitch, yaw, roll


def evaluate_iris_gaze(landmarks, img_w: int, img_h: int) -> tuple[bool, bool, str]:
    """
    Compute iris positions relative to eye corners for both eyes.
    Returns (eyes_visible, iris_centered, detail_label).
    """
    if len(landmarks) < 478:
        return False, False, "NOT CLEAR"

    def single_eye_ratios(outer_idx: int, inner_idx: int, top_idx: int, bot_idx: int, iris_idx: int):
        ox, oy = landmarks[outer_idx].x * img_w, landmarks[outer_idx].y * img_h
        ix, iy = landmarks[inner_idx].x * img_w, landmarks[inner_idx].y * img_h
        tx, ty = landmarks[top_idx].x * img_w, landmarks[top_idx].y * img_h
        bx, by = landmarks[bot_idx].x * img_w, landmarks[bot_idx].y * img_h
        gx, gy = landmarks[iris_idx].x * img_w, landmarks[iris_idx].y * img_h

        eye_w = max(abs(ix - ox), 1e-5)
        eye_h = max(abs(by - ty), 1e-5)
        if (eye_h / eye_w) < EYE_OPEN_MIN_RATIO:
            return None  # eye closed or squinted

        x_min = min(ox, ix)
        y_min = min(ty, by)
        h_ratio = (gx - x_min) / eye_w
        v_ratio = (gy - y_min) / eye_h
        return h_ratio, v_ratio

    left = single_eye_ratios(33, 133, 159, 145, 468)
    right = single_eye_ratios(362, 263, 386, 374, 473)
    if left is None or right is None:
        return False, False, "NOT CLEAR"

    lh, lv = left
    rh, rv = right
    h_ok = (abs(lh - 0.5) <= EYE_IRIS_H_TOL) and (abs(rh - 0.5) <= EYE_IRIS_H_TOL)
    v_ok = (abs(lv - 0.5) <= EYE_IRIS_V_TOL) and (abs(rv - 0.5) <= EYE_IRIS_V_TOL)

    if h_ok and v_ok:
        return True, True, "GOOD"
    return True, False, "LOOKING AWAY"


class InterviewVideoProcessor:
    """Face, eye, gaze, and head-pose processor using MediaPipe FaceLandmarker + YuNet/Haar fallbacks."""

    def __init__(self, store=None, running_mode: str = "IMAGE"):
        self.lock = threading.Lock()
        # SESSION: optional SessionStore shared on one clock
        self.store = store
        self.running_mode = str(running_mode or "IMAGE").upper()
        self._last_video_ts_ms: int = -1
        self.frame_count = 0
        self._first_logged = False
        if self.store is not None:
            self.store.log_event("VideoProcessor mounted")
        self.last_debug_save = 0.0
        self.debug_mode = os.environ.get("DEBUG_FRAMES") == "1"

        # Distinct counters tracked for reporting
        self.total_analyzed = 0
        self.face_frames = 0
        self.eye_frames = 0
        self.eye_contact_good = 0
        self.head_centered = 0
        self.no_face_frames = 0
        self.looking_away_or_down_frames = 0
        self.looking_down_frames = 0
        self.low_light_frames = 0
        self.last_low_light = False
        self.resolution = ""
        self.active_detector = "Initializing"

        # Overlay state (updated every PROCESS_EVERY_N_FRAMES)
        self.primary_face = None
        self.left_eye_pts = None
        self.right_eye_pts = None
        self.iris_centers = []
        self.eye_contact_label = "NOT CLEAR"
        self.head_position_label = "NOT DETECTED"

        # Initialize Primary: MediaPipe FaceLandmarker (Tasks API)
        self.mp_landmarker = None
        self._mp_mod = None
        lm_path = ensure_model_file(LANDMARKER_MODEL_PATH, LANDMARKER_MODEL_URL, "MediaPipe FaceLandmarker")
        if lm_path:
            try:
                import mediapipe as mp
                from mediapipe.tasks import python as mp_python
                from mediapipe.tasks.python import vision as mp_vision

                mode_enum = (
                    mp_vision.RunningMode.VIDEO
                    if self.running_mode == "VIDEO"
                    else mp_vision.RunningMode.IMAGE
                )
                opts = mp_vision.FaceLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=lm_path),
                    running_mode=mode_enum,
                    num_faces=1,
                    min_face_detection_confidence=MP_MIN_FACE_CONF,
                    min_face_presence_confidence=MP_MIN_PRESENCE_CONF,
                    min_tracking_confidence=MP_MIN_TRACKING_CONF,
                )
                self.mp_landmarker = mp_vision.FaceLandmarker.create_from_options(opts)
                self._mp_mod = mp
                self.active_detector = "MediaPipe FaceLandmarker"
                logger.info("Primary detector active: MediaPipe FaceLandmarker (Tasks API)")
            except Exception as exc:
                logger.warning("MediaPipe FaceLandmarker init failed: %s", exc)

        # Fallback 1: OpenCV YuNet
        self.yunet = None
        yn_path = ensure_model_file(YUNET_MODEL_PATH, YUNET_MODEL_URL, "OpenCV YuNet")
        if yn_path and hasattr(cv2, "FaceDetectorYN"):
            try:
                self.yunet = cv2.FaceDetectorYN.create(
                    yn_path, "", (DETECTION_WIDTH, 360), score_threshold=YUNET_SCORE_THRESHOLD
                )
                if self.mp_landmarker is None:
                    self.active_detector = "OpenCV YuNet"
                    logger.info("Fallback 1 detector active: OpenCV YuNet")
            except Exception as exc:
                logger.warning("YuNet init failed: %s", exc)

        # Fallback 2: Haar frontal face cascade (face bbox only)
        face_cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.haar_face = cv2.CascadeClassifier(face_cascade_path)
        if self.mp_landmarker is None and self.yunet is None:
            assert not self.haar_face.empty(), f"Haar face cascade failed: {face_cascade_path}"
            self.active_detector = "OpenCV Haar (fallback)"
            logger.info("Fallback 2 detector active: OpenCV Haar")

    def get_snapshot(self) -> dict:
        """Thread-safe snapshot of accumulated metrics."""
        with self.lock:
            return {
                "total_analyzed": self.total_analyzed,
                "face_frames": self.face_frames,
                "eye_frames": self.eye_frames,
                "eye_contact_good": self.eye_contact_good,
                "head_centered": self.head_centered,
                "no_face_frames": self.no_face_frames,
                "looking_away_or_down_frames": self.looking_away_or_down_frames,
                "looking_down_frames": self.looking_down_frames,
                "low_light_frames": self.low_light_frames,
                "last_low_light": self.last_low_light,
                "resolution": self.resolution,
                "active_detector": self.active_detector,
            }

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        if self.mp_landmarker is not None and hasattr(self.mp_landmarker, "close"):
            try:
                self.mp_landmarker.close()
            except Exception as exc:
                logger.warning("Failed to close MediaPipe FaceLandmarker: %s", exc)
            self.mp_landmarker = None

    def _detect_with_mediapipe(self, clahe_bgr: np.ndarray, timestamp_ms: int | None = None):
        if self.mp_landmarker is None or self._mp_mod is None:
            return None
        rgb = cv2.cvtColor(clahe_bgr, cv2.COLOR_BGR2RGB)
        mp_img = self._mp_mod.Image(image_format=self._mp_mod.ImageFormat.SRGB, data=rgb)
        if self.running_mode == "VIDEO":
            ts_ms = 0 if timestamp_ms is None else max(0, int(timestamp_ms))
            if ts_ms <= self._last_video_ts_ms:
                ts_ms = self._last_video_ts_ms + 1
            self._last_video_ts_ms = ts_ms
            out = self.mp_landmarker.detect_for_video(mp_img, ts_ms)
        else:
            out = self.mp_landmarker.detect(mp_img)
        if out.face_landmarks:
            return out.face_landmarks[0]
        return None

    def _detect_with_yunet(self, clahe_bgr: np.ndarray, raw_bgr: np.ndarray, det_w: int, det_h: int):
        if self.yunet is None:
            return None
        self.yunet.setInputSize((det_w, det_h))
        for img_cand in (clahe_bgr, raw_bgr):
            _, faces = self.yunet.detect(img_cand)
            if faces is not None and len(faces) > 0:
                x, y, w, h = faces[0][:4]
                return (int(x), int(y), int(w), int(h))
        return None

    def _detect_with_haar(self, clahe_gray: np.ndarray, det_w: int):
        if self.haar_face.empty():
            return None
        min_face = max(48, det_w // 7)
        faces = self.haar_face.detectMultiScale(
            clahe_gray, scaleFactor=1.1, minNeighbors=4, minSize=(min_face, min_face)
        )
        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
            return (int(x), int(y), int(w), int(h))
        return None

    def analyze_frame(self, image: np.ndarray, timestamp_s: float = 0.0, is_rgb: bool = False) -> dict:
        """
        Analyze a single decoded frame (RGB or BGR, unmirrored) for face, eyes, gaze, head pose, and lighting.
        Updates accumulated counters, appends to optional self.store, and returns a record dict.
        """
        if is_rgb:
            image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        else:
            image_bgr = image
        img_h, img_w = image_bgr.shape[:2]

        det_w = min(DETECTION_WIDTH, img_w)
        det_h = max(1, int(round(img_h * (det_w / max(img_w, 1)))))
        small_bgr = cv2.resize(image_bgr, (det_w, det_h), interpolation=cv2.INTER_AREA)
        clahe_bgr = preprocess_clahe(small_bgr)
        raw_gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
        sx, sy = img_w / det_w, img_h / det_h

        self.primary_face = None
        self.left_eye_pts = None
        self.right_eye_pts = None
        self.iris_centers = []
        self.eye_contact_label = "NO FACE"
        self.head_position_label = "NOT DETECTED"

        detector_used = self.active_detector
        ts_ms = max(0, int(round(float(timestamp_s) * 1000.0)))
        landmarks = self._detect_with_mediapipe(clahe_bgr, timestamp_ms=ts_ms)
        face_bbox_det = None
        looking_down = False
        eyes_visible = False
        eye_contact = False
        head_center = False

        if landmarks is not None:
            detector_used = "MediaPipe FaceLandmarker"
            xs = [lm.x * img_w for lm in landmarks[:468]]
            ys = [lm.y * img_h for lm in landmarks[:468]]
            fx, fy = max(0, int(min(xs))), max(0, int(min(ys)))
            fw, fh = max(1, int(max(xs)) - fx), max(1, int(max(ys)) - fy)
            self.primary_face = (fx, fy, fw, fh)
            face_bbox_det = (int(fx / sx), int(fy / sy), max(1, int(fw / sx)), max(1, int(fh / sy)))

            self.left_eye_pts = np.array(
                [(int(landmarks[i].x * img_w), int(landmarks[i].y * img_h)) for i in LEFT_EYE_CONTOUR],
                dtype=np.int32,
            )
            self.right_eye_pts = np.array(
                [(int(landmarks[i].x * img_w), int(landmarks[i].y * img_h)) for i in RIGHT_EYE_CONTOUR],
                dtype=np.int32,
            )
            if len(landmarks) >= 478:
                self.iris_centers = [
                    (int(landmarks[468].x * img_w), int(landmarks[468].y * img_h)),
                    (int(landmarks[473].x * img_w), int(landmarks[473].y * img_h)),
                ]

            pitch, yaw, _roll = estimate_head_pose(landmarks, img_w, img_h)
            if pitch < HEAD_PITCH_DOWN_MIN_DEG:
                self.head_position_label = "DOWN"
                looking_down = True
            elif pitch > HEAD_PITCH_UP_MAX_DEG:
                self.head_position_label = "UP"
            elif yaw > HEAD_YAW_MAX_DEG:
                self.head_position_label = "LEFT"
            elif yaw < -HEAD_YAW_MAX_DEG:
                self.head_position_label = "RIGHT"
            else:
                self.head_position_label = "CENTER"
                head_center = True

            eyes_visible, iris_ok, gaze_lbl = evaluate_iris_gaze(landmarks, img_w, img_h)
            if looking_down:
                # Looking down always counts as NOT making eye contact
                self.eye_contact_label = "LOOKING DOWN"
                eye_contact = False
            elif not head_center:
                self.eye_contact_label = "LOOKING AWAY"
                eye_contact = False
            elif iris_ok:
                self.eye_contact_label = "GOOD"
                eye_contact = True
            else:
                self.eye_contact_label = gaze_lbl
                eye_contact = False
        else:
            # Fallback 1: YuNet (tries CLAHE first, then raw downscaled BGR)
            fb_box = self._detect_with_yunet(clahe_bgr, small_bgr, det_w, det_h)
            if fb_box is not None:
                detector_used = "OpenCV YuNet"
            else:
                # Fallback 2: Haar (face bbox only)
                clahe_gray = cv2.cvtColor(clahe_bgr, cv2.COLOR_BGR2GRAY)
                fb_box = self._detect_with_haar(clahe_gray, det_w)
                if fb_box is not None:
                    detector_used = "OpenCV Haar (fallback)"

            if fb_box is not None:
                face_bbox_det = fb_box
                bx, by, bw, bh = fb_box
                fx, fy = max(0, int(round(bx * sx))), max(0, int(round(by * sy)))
                fw, fh = max(1, int(round(bw * sx))), max(1, int(round(bh * sy)))
                self.primary_face = (fx, fy, fw, fh)
                face_cx = fx + fw / 2.0
                offset = (face_cx - img_w / 2.0) / max(img_w, 1)
                if abs(offset) < 0.15:
                    self.head_position_label = "CENTER"
                    head_center = True
                elif offset < 0:
                    self.head_position_label = "LEFT"
                else:
                    self.head_position_label = "RIGHT"
                self.eye_contact_label = "NOT CLEAR"

        is_low_light, _mean_b, _diff = measure_lighting(raw_gray, face_bbox_det)

        if detector_used != self.active_detector:
            logger.info("Active detector switched to: %s", detector_used)

        res_str = f"{img_w}x{img_h}"
        with self.lock:
            self.total_analyzed += 1
            self.resolution = res_str
            self.active_detector = detector_used
            self.last_low_light = is_low_light
            if is_low_light:
                self.low_light_frames += 1

            if self.primary_face is None:
                self.no_face_frames += 1
            else:
                self.face_frames += 1
                if eyes_visible:
                    self.eye_frames += 1
                if eye_contact:
                    self.eye_contact_good += 1
                else:
                    self.looking_away_or_down_frames += 1
                    if looking_down:
                        self.looking_down_frames += 1
                if head_center:
                    self.head_centered += 1

        if self.store is not None:
            self.store.add_video_record(
                face_found=(self.primary_face is not None),
                eye_visible=eyes_visible,
                eye_contact=eye_contact,
                looking_down=looking_down,
                head_centered=head_center,
                low_light=is_low_light,
                resolution=res_str,
                active_detector=detector_used,
            )

        return {
            "t": round(float(timestamp_s), 4),
            "face_found": self.primary_face is not None,
            "eye_visible": bool(eyes_visible),
            "eye_contact": bool(eye_contact),
            "looking_down": bool(looking_down),
            "head_centered": bool(head_center),
            "low_light": bool(is_low_light),
            "resolution": res_str,
            "detector": detector_used,
        }

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        if not self._first_logged:
            self._first_logged = True
            if self.store is not None:
                self.store.mark_first_video_frame()
        image = frame.to_ndarray(format="bgr24")
        image = cv2.flip(image, 1)
        img_h, img_w = image.shape[:2]
        self.frame_count += 1

        # Optional DEBUG_FRAMES=1 capture (1 frame per second)
        if self.debug_mode:
            now = time.monotonic()
            if (now - self.last_debug_save) >= DEBUG_SAVE_INTERVAL_S:
                self.last_debug_save = now
                os.makedirs(DEBUG_FRAMES_DIR, exist_ok=True)
                fname = os.path.join(DEBUG_FRAMES_DIR, f"frame_{int(time.time() * 1000)}.png")
                cv2.imwrite(fname, image)

        if self.frame_count % PROCESS_EVERY_N_FRAMES == 0:
            self.analyze_frame(image, timestamp_s=time.monotonic(), is_rgb=False)

        # --- Draw editorial monochrome overlays ---
        WHITE = (245, 245, 245)     # #F5F5F5
        GREY = (138, 138, 138)      # #8A8A8A
        BLACK = (0, 0, 0)           # #000000
        BORDER = (31, 31, 31)       # #1F1F1F
        DOT_GOOD = (138, 176, 127)  # #7FB08A
        DOT_WARN = (91, 161, 201)   # #C9A15B
        DOT_BAD = (106, 106, 196)   # #C46A6A

        line_thick = max(1, int(round(img_h / 720.0)))

        # Face corner brackets (thin 1px white lines)
        if self.primary_face is not None:
            fx, fy, fw, fh = self.primary_face
            b = max(12, int(round(min(fw, fh) * 0.16)))
            x1, y1, x2, y2 = fx, fy, fx + fw, fy + fh
            cv2.line(image, (x1, y1), (x1 + b, y1), WHITE, line_thick, cv2.LINE_AA)
            cv2.line(image, (x1, y1), (x1, y1 + b), WHITE, line_thick, cv2.LINE_AA)
            cv2.line(image, (x2, y1), (x2 - b, y1), WHITE, line_thick, cv2.LINE_AA)
            cv2.line(image, (x2, y1), (x2, y1 + b), WHITE, line_thick, cv2.LINE_AA)
            cv2.line(image, (x1, y2), (x1 + b, y2), WHITE, line_thick, cv2.LINE_AA)
            cv2.line(image, (x1, y2), (x1, y2 - b), WHITE, line_thick, cv2.LINE_AA)
            cv2.line(image, (x2, y2), (x2 - b, y2), WHITE, line_thick, cv2.LINE_AA)
            cv2.line(image, (x2, y2), (x2, y2 - b), WHITE, line_thick, cv2.LINE_AA)

        # Thin grey eye contour outlines + iris center dot
        if self.left_eye_pts is not None:
            cv2.polylines(image, [self.left_eye_pts], True, GREY, line_thick, cv2.LINE_AA)
        if self.right_eye_pts is not None:
            cv2.polylines(image, [self.right_eye_pts], True, GREY, line_thick, cv2.LINE_AA)
        for ix, iy in self.iris_centers:
            cv2.circle(image, (ix, iy), max(2, line_thick + 1), WHITE, -1, cv2.LINE_AA)

        # Top-left solid black status pills with small colored dot
        if self.primary_face is not None:
            face_txt, face_dot = "FACE  DETECTED", DOT_GOOD
        elif self.last_low_light:
            face_txt, face_dot = "LOW LIGHT OR BACKLIT", DOT_WARN
        else:
            face_txt, face_dot = "FACE  NOT DETECTED", DOT_BAD

        if self.eye_contact_label == "GOOD":
            eye_txt, eye_dot = "EYES  GOOD", DOT_GOOD
        elif self.eye_contact_label == "SLIGHTLY AWAY":
            eye_txt, eye_dot = "EYES  SLIGHTLY AWAY", DOT_WARN
        elif self.eye_contact_label == "NOT CLEAR":
            eye_txt, eye_dot = "EYES  NOT CLEAR", DOT_WARN
        elif self.eye_contact_label == "LOOKING DOWN":
            eye_txt, eye_dot = "EYES  LOOKING DOWN", DOT_BAD
        elif self.eye_contact_label == "LOOKING AWAY":
            eye_txt, eye_dot = "EYES  LOOKING AWAY", DOT_BAD
        else:
            eye_txt, eye_dot = "EYES  NO FACE", DOT_BAD

        if self.head_position_label == "CENTER":
            head_txt, head_dot = "HEAD  CENTER", DOT_GOOD
        elif self.head_position_label in ("LEFT", "RIGHT", "UP"):
            head_txt, head_dot = f"HEAD  {self.head_position_label}", DOT_WARN
        elif self.head_position_label == "DOWN":
            head_txt, head_dot = "HEAD  LOOKING DOWN", DOT_BAD
        else:
            head_txt, head_dot = "HEAD  NOT DETECTED", DOT_BAD

        scale = max(0.45, img_h / 1150.0)
        font_thick = max(1, int(round(img_h / 720.0)))
        pad_x = max(10, int(round(12 * img_h / 720.0)))
        pad_y = max(6, int(round(7 * img_h / 720.0)))
        dot_r = max(3, int(round(3.5 * img_h / 720.0)))
        gap_y = max(6, int(round(6 * img_h / 720.0)))
        cur_y = max(12, int(round(14 * img_h / 720.0)))
        start_x = cur_y

        for txt, dot_col in [(face_txt, face_dot), (eye_txt, eye_dot), (head_txt, head_dot)]:
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, font_thick)
            pill_w = pad_x * 2 + dot_r * 2 + int(round(dot_r * 2.2)) + tw
            pill_h = th + pad_y * 2
            cv2.rectangle(image, (start_x, cur_y), (start_x + pill_w, cur_y + pill_h), BLACK, -1)
            cv2.rectangle(image, (start_x, cur_y), (start_x + pill_w, cur_y + pill_h), BORDER, 1)
            dot_cx = start_x + pad_x + dot_r
            dot_cy = cur_y + pill_h // 2
            cv2.circle(image, (dot_cx, dot_cy), dot_r, dot_col, -1, cv2.LINE_AA)
            text_x = dot_cx + dot_r + int(round(dot_r * 2.2))
            text_y = cur_y + pad_y + th
            cv2.putText(
                image, txt, (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX, scale, WHITE, font_thick, cv2.LINE_AA
            )
            cur_y += pill_h + gap_y

        return av.VideoFrame.from_ndarray(image, format="bgr24")


def warm_detector_assets() -> dict[str, bool]:
    """
    Warm MediaPipe FaceLandmarker + YuNet + Haar model init on app load
    so offline frame analysis starts immediately.
    """
    proc = InterviewVideoProcessor(store=None, running_mode="IMAGE")
    ready = {
        "mediapipe": proc.mp_landmarker is not None,
        "yunet": proc.yunet is not None,
        "haar": not proc.haar_face.empty(),
    }
    proc.close()
    return ready
