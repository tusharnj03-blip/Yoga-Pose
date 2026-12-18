"""
predict.py  —  Yoga Pose AI  (v2)
----------------------------------
Real-time yoga pose prediction from webcam or a single image file.
Compatible with mediapipe >= 0.10 (Tasks API).

Features:
  • Premium HUD overlay with per-class confidence bars
  • Smoothed FPS counter (rolling average)
  • Confidence smoothing (exponential moving average)
  • Pose-hold timer — tracks how long you hold the current pose
  • 's' key  → save screenshot   |   'r' key  → reset hold timer
  • 'q' key  → quit

Usage:
    python src/predict.py                          # webcam live
    python src/predict.py --image path/to/img      # single image
    python src/predict.py --debug                  # + skeleton overlay
    python src/predict.py --cam 1                  # use camera index 1
"""

import argparse
import sys
import time
import collections
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

# ── pose scorer ────────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
try:
    from pose_score import score_pose as _score_pose
    SCORER_AVAILABLE = True
except ImportError:
    SCORER_AVAILABLE = False
    def _score_pose(label, lms): return 0.0, []


# ── paths ────────────────────────────────────────────────────────────────────
DATA_DIR   = Path("data")
MODEL_PATH = DATA_DIR / "yoga_model.h5"
LABEL_PATH = DATA_DIR / "label_encoder.npy"
MP_MODEL   = DATA_DIR / "pose_landmarker.task"

# ── colour palette (BGR) ──────────────────────────────────────────────────────
# Each pose gets a distinct accent colour
POSE_COLORS_BGR = {
    "tree":                 (96,  69, 233),   # rose-red
    "warrior":              (35, 166, 245),   # amber
    "downdog":              (33, 211, 126),   # green
    "cobra":                (194, 227,  80),  # teal
    "chair":                (224,  16, 189),  # purple
    "triangle":             (226, 144,  74),  # blue
    "mountain":             (234, 237, 168),  # pale cyan
    "plank":                (107, 107, 255),  # coral
    "seated_forward_bend":  (132, 245, 195),  # lime
}
DEFAULT_COLOR = (200, 200, 200)

PAL = {
    "panel_bg": (18, 14, 40),
    "accent":   (233, 215, 96),
    "text":     (230, 230, 255),
    "muted":    (120, 110, 160),
    "bar_bg":   (50,  40,  80),
    "white":    (255, 255, 255),
    "success":  (80,  210, 120),
    "danger":   (60,  70,  220),
}

# ── MediaPipe full-body connections ───────────────────────────────────────────
POSE_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,7),(0,4),(4,5),(5,6),(6,8),
    (9,10),
    (11,12),(11,13),(13,15),(15,17),(15,19),(17,19),
    (12,14),(14,16),(16,18),(16,20),(18,20),
    (11,23),(12,24),(23,24),
    (23,25),(24,26),(25,27),(26,28),
    (27,29),(28,30),(29,31),(30,32),(27,31),(28,32),
]


# ── Loaders ──────────────────────────────────────────────────────────────────
def load_model_and_labels():
    if not MODEL_PATH.exists() or not LABEL_PATH.exists():
        print("[ERROR] Trained model or labels not found.")
        print("        Run 'python run_pipeline.py' first.")
        sys.exit(1)
    import tensorflow as tf
    model  = tf.keras.models.load_model(str(MODEL_PATH))
    labels = np.load(str(LABEL_PATH), allow_pickle=True)
    return model, labels


def make_landmarker():
    if not MP_MODEL.exists():
        print(f"[ERROR] Pose landmarker model not found at '{MP_MODEL}'.")
        sys.exit(1)
    base = mp_python.BaseOptions(model_asset_path=str(MP_MODEL))
    opts = mp_vision.PoseLandmarkerOptions(
        base_options=base,
        running_mode=mp_vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.4,
        min_pose_presence_confidence=0.4,
        min_tracking_confidence=0.4,
    )
    return mp_vision.PoseLandmarker.create_from_options(opts)


# ── Features ─────────────────────────────────────────────────────────────────
def get_features(pose_landmarks) -> np.ndarray:
    feats = []
    for lm in pose_landmarks:
        feats.extend([lm.x, lm.y, lm.z, lm.visibility])
    return np.array(feats, dtype=np.float32)


# ── Drawing helpers ───────────────────────────────────────────────────────────
def draw_skeleton(frame, landmarks, color=(233, 215, 96)):
    h, w = frame.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in POSE_CONNECTIONS:
        if a < len(pts) and b < len(pts):
            cv2.line(frame, pts[a], pts[b], color, 2, cv2.LINE_AA)
    for pt in pts:
        cv2.circle(frame, pt, 5, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, pt, 5, color, 1, cv2.LINE_AA)


def rounded_rect(img, pt1, pt2, color, alpha=0.82, radius=14, thickness=-1):
    overlay = img.copy()
    x1, y1 = pt1; x2, y2 = pt2; r = radius
    cv2.rectangle(overlay, (x1+r, y1),   (x2-r, y2),   color, thickness)
    cv2.rectangle(overlay, (x1,   y1+r), (x2,   y2-r), color, thickness)
    for cx, cy in [(x1+r, y1+r), (x2-r, y1+r), (x1+r, y2-r), (x2-r, y2-r)]:
        cv2.circle(overlay, (cx, cy), r, color, thickness)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)


def put_text_shadow(img, text, pos, font, scale, color, thickness=1):
    """Draw text with a subtle shadow for legibility."""
    x, y = pos
    cv2.putText(img, text, (x+1, y+1), font, scale, (0, 0, 0),   thickness+1, cv2.LINE_AA)
    cv2.putText(img, text, (x,   y),   font, scale, color, thickness,   cv2.LINE_AA)


def draw_hud(
    frame,
    pred_label: str,
    probs: np.ndarray,
    labels: np.ndarray,
    fps: float,
    hold_secs: float,
    screenshot_count: int,
    form_score: float = 0.0,
):
    h, w = frame.shape[:2]
    font    = cv2.FONT_HERSHEY_SIMPLEX
    panel_w = 250
    pad     = 12
    px      = w - panel_w - pad

    # ── Panel background
    rounded_rect(frame, (px, pad), (w - pad, h - pad), PAL["panel_bg"], alpha=0.80)

    pose_color = POSE_COLORS_BGR.get(pred_label, DEFAULT_COLOR)

    # ── Header
    put_text_shadow(frame, "YOGA POSE AI", (px+10, pad+28), font, 0.48, PAL["accent"], 1)
    cv2.line(frame, (px+6, pad+36), (w-pad-6, pad+36), PAL["accent"], 1)

    # ── Pose label
    display_lbl = pred_label.replace("_", " ").upper()
    cv2.putText(frame, display_lbl,
                (px+10, pad+68), font, 0.70, pose_color, 2, cv2.LINE_AA)

    # ── Confidence %
    top_conf = float(probs.max())
    cv2.putText(frame, f"{top_conf*100:.1f}% confident",
                (px+10, pad+86), font, 0.36, PAL["text"], 1, cv2.LINE_AA)

    # ── Form score bar
    if form_score > 0:
        sc_col = (PAL["success"] if form_score >= 80
                  else ((35, 166, 245) if form_score >= 60 else PAL["danger"]))
        cv2.putText(frame, f"Form: {form_score:.0f}/100",
                    (px+10, pad+102), font, 0.36, sc_col, 1, cv2.LINE_AA)
        bar_w  = panel_w - 30
        filled = int(bar_w * form_score / 100)
        cv2.rectangle(frame, (px+10, pad+106), (px+10+bar_w, pad+114), PAL["bar_bg"], -1)
        if filled > 0:
            cv2.rectangle(frame, (px+10, pad+106), (px+10+filled, pad+114), sc_col, -1)

    # ── Divider
    div_y = pad + (120 if form_score > 0 else 100)
    cv2.line(frame, (px+6, div_y), (w-pad-6, div_y), PAL["bar_bg"], 1)

    # ── Per-class confidence bars
    cy = div_y + 16
    bw_max = panel_w - 52
    sorted_idx = np.argsort(probs)[::-1]
    for i in sorted_idx:
        lbl  = labels[i]
        prob = float(probs[i])
        is_top = (lbl == pred_label)
        lc  = POSE_COLORS_BGR.get(lbl, DEFAULT_COLOR) if is_top else PAL["muted"]
        bc  = POSE_COLORS_BGR.get(lbl, DEFAULT_COLOR) if is_top else (60, 50, 90)
        bw  = int(bw_max * prob)

        # Label
        put_text_shadow(frame, lbl, (px+10, cy), font, 0.36, lc, 1)
        # Background bar
        cv2.rectangle(frame, (px+10, cy+4),  (px+10+bw_max, cy+13), PAL["bar_bg"], -1)
        # Filled bar
        if bw > 0:
            cv2.rectangle(frame, (px+10, cy+4), (px+10+bw, cy+13), bc, -1)
        # % text
        pct_str = f"{prob*100:.0f}%"
        cv2.putText(frame, pct_str, (px+10+bw_max+4, cy+13),
                    font, 0.32, lc if is_top else PAL["muted"], 1, cv2.LINE_AA)
        cy += 34

    # ── Divider
    cv2.line(frame, (px+6, cy+2), (w-pad-6, cy+2), PAL["bar_bg"], 1)
    cy += 14

    # ── Hold timer
    hold_str  = f"Hold: {hold_secs:.1f}s"
    hold_color = PAL["success"] if hold_secs >= 5.0 else PAL["text"]
    put_text_shadow(frame, hold_str, (px+10, cy), font, 0.42, hold_color, 1)
    if hold_secs >= 5.0:
        put_text_shadow(frame, "GREAT HOLD!", (px+10, cy+18), font, 0.36, PAL["success"], 1)
    cy += 34

    # ── FPS
    put_text_shadow(frame, f"FPS  {fps:.0f}", (px+10, h - pad - 28), font, 0.38, PAL["muted"], 1)

    # ── Screenshot counter
    if screenshot_count > 0:
        ss_str = f"Saved: {screenshot_count}"
        put_text_shadow(frame, ss_str, (px+10, h - pad - 10), font, 0.34, PAL["accent"], 1)

    # ── Big bottom-left label
    put_text_shadow(frame, pred_label.capitalize(), (16, h - 28),
                    font, 1.4, pose_color, 3)

    # ── Controls hint (bottom right of non-panel area)
    hint_x = 10
    hint_y = h - 60
    for line in ["q: quit", "s: screenshot", "r: reset timer"]:
        cv2.putText(frame, line, (hint_x, hint_y), font, 0.32, PAL["muted"], 1, cv2.LINE_AA)
        hint_y += 14


# ── Single-image mode ─────────────────────────────────────────────────────────
def predict_image_file(image_path: str, model, labels, debug: bool):
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        print(f"[ERROR] Cannot read: {image_path}")
        sys.exit(1)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    landmarker = make_landmarker()
    mp_img  = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
    result  = landmarker.detect(mp_img)
    landmarker.close()

    if not result.pose_landmarks:
        print("[WARN] No pose detected.")
        cv2.putText(img_bgr, "No pose detected", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (60, 60, 220), 2, cv2.LINE_AA)
        cv2.imshow("Yoga Pose AI", img_bgr)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    feats      = get_features(result.pose_landmarks[0]).reshape(1, -1)
    probs      = model.predict(feats, verbose=0)[0]
    pred_label = labels[int(np.argmax(probs))]

    pose_color = POSE_COLORS_BGR.get(pred_label, DEFAULT_COLOR)
    if debug:
        draw_skeleton(img_bgr, result.pose_landmarks[0], pose_color)

    draw_hud(img_bgr, pred_label, probs, labels, fps=0.0,
             hold_secs=0.0, screenshot_count=0)
    print(f"Prediction: {pred_label}  ({probs.max()*100:.1f}%)")
    cv2.imshow("Yoga Pose AI – Image", img_bgr)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ── Webcam / live mode ────────────────────────────────────────────────────────
def predict_webcam(model, labels, debug: bool, cam_index: int):
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        print(f"[ERROR] Could not open camera index {cam_index}.")
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)
    cap.set(cv2.CAP_PROP_FPS,            30)

    landmarker = make_landmarker()

    # Smoothing state
    fps_history   = collections.deque(maxlen=20)
    smooth_probs  = np.zeros(len(labels), dtype=np.float32)
    EMA_ALPHA     = 0.35           # exponential moving average factor
    pred_label    = "detecting…"
    prev_label    = ""
    hold_start    = time.time()
    hold_secs     = 0.0
    screenshot_ct = 0
    prev_time     = time.time()

    print("Webcam running.")
    print("  q → quit   s → screenshot   r → reset hold timer   d → toggle skeleton")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # ── FPS
        now = time.time()
        fps_history.append(1.0 / max(now - prev_time, 1e-6))
        fps = float(np.mean(fps_history))
        prev_time = now

        # ── Pose detection
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img  = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
        result  = landmarker.detect(mp_img)

        form_score = 0.0
        if result.pose_landmarks:
            lms    = result.pose_landmarks[0]
            feats  = get_features(lms).reshape(1, -1)
            raw    = model.predict(feats, verbose=0)[0]
            # Exponential moving average for stability
            smooth_probs = EMA_ALPHA * raw + (1 - EMA_ALPHA) * smooth_probs
            pred_label   = labels[int(np.argmax(smooth_probs))]

            pose_color = POSE_COLORS_BGR.get(pred_label, DEFAULT_COLOR)
            if debug:
                draw_skeleton(frame, lms, pose_color)

            # ── Form score
            if SCORER_AVAILABLE:
                form_score, _ = _score_pose(pred_label, lms)

            # ── Hold timer
            if pred_label == prev_label:
                hold_secs = now - hold_start
            else:
                hold_start = now
                hold_secs  = 0.0
                prev_label = pred_label

        draw_hud(frame, pred_label, smooth_probs, labels, fps, hold_secs, screenshot_ct, form_score)
        cv2.imshow("Yoga Pose AI – Live", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            path = DATA_DIR / f"screenshot_{int(time.time())}.png"
            cv2.imwrite(str(path), frame)
            screenshot_ct += 1
            print(f"  Screenshot saved → {path}")
        elif key == ord("r"):
            hold_start = time.time()
            hold_secs  = 0.0
            print("  Hold timer reset.")
        elif key == ord("d"):
            debug = not debug
            print(f"  Skeleton overlay: {'ON' if debug else 'OFF'}")

    cap.release()
    landmarker.close()
    cv2.destroyAllWindows()
    print("Done.")


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="Yoga Pose AI – real-time prediction")
    ap.add_argument("--image", type=str,  default=None,  help="Path to a single image")
    ap.add_argument("--debug", action="store_true",      help="Show skeleton overlay")
    ap.add_argument("--cam",   type=int,  default=0,     help="Camera device index (default 0)")
    args = ap.parse_args()

    model, labels = load_model_and_labels()
    print(f"Model loaded  |  Classes: {list(labels)}")

    if args.image:
        predict_image_file(args.image, model, labels, args.debug)
    else:
        predict_webcam(model, labels, args.debug, args.cam)


if __name__ == "__main__":
    main()
