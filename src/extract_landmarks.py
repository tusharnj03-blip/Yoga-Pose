"""
extract_landmarks.py
--------------------
Extracts MediaPipe pose landmarks from synthetic images and saves them
to data/yoga_landmarks.csv.

Compatible with mediapipe >= 0.10 (Tasks API).
"""

import os
import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import cv2
import numpy as np
import pandas as pd
from pathlib import Path

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from preprocess import load_and_resize, augment_image


# ── paths ────────────────────────────────────────────────────────────────────
RAW_DIR    = Path("data/raw")
OUTPUT_CSV = Path("data/yoga_landmarks.csv")
MODEL_FILE = Path("data/pose_landmarker.task")


def make_landmarker():
    """Create a PoseLandmarker configured for static-image inference."""
    if not MODEL_FILE.exists():
        print(f"[ERROR] Pose landmarker model not found at '{MODEL_FILE}'.")
        print("        Run the following to download it:")
        print("            python -c \"import urllib.request; urllib.request.urlretrieve(")
        print("              'https://storage.googleapis.com/mediapipe-models/pose_landmarker/")
        print("               pose_landmarker_lite/float16/latest/pose_landmarker_lite.task',")
        print("              'data/pose_landmarker.task')\"")
        sys.exit(1)

    base_options = mp_python.BaseOptions(model_asset_path=str(MODEL_FILE))
    options = mp_vision.PoseLandmarkerOptions(
        base_options=base_options,
        output_segmentation_masks=False,
        num_poses=1,
        min_pose_detection_confidence=0.3,
        min_pose_presence_confidence=0.3,
        min_tracking_confidence=0.3,
        running_mode=mp_vision.RunningMode.IMAGE,
    )
    return mp_vision.PoseLandmarker.create_from_options(options)


def get_landmark_features(pose_landmarks) -> list:
    """Flatten 33 landmarks (x, y, z, visibility) → 132-element list."""
    features = []
    for lm in pose_landmarks:
        features.extend([lm.x, lm.y, lm.z, lm.visibility])
    return features


def process_image(landmarker, image_rgb: np.ndarray, label: str,
                  file_name: str, dataset_rows: list) -> bool:
    """Detect pose in one image and append a row to dataset_rows."""
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
    result   = landmarker.detect(mp_image)

    if result.pose_landmarks:
        features = get_landmark_features(result.pose_landmarks[0])
        dataset_rows.append([file_name, label] + features)
        return True
    return False


def main():
    OUTPUT_CSV.parent.mkdir(exist_ok=True)

    if not RAW_DIR.exists():
        print(f"[ERROR] '{RAW_DIR}' does not exist. Run generate_synthetic_data.py first.")
        sys.exit(1)

    pose_dirs = [d for d in RAW_DIR.iterdir() if d.is_dir()]
    if not pose_dirs:
        print(f"[ERROR] No pose sub-folders found in '{RAW_DIR}'.")
        sys.exit(1)

    # Column names: filename, label, lm_0_x … lm_32_v
    feature_cols = []
    for i in range(33):
        feature_cols.extend([f"lm_{i}_x", f"lm_{i}_y", f"lm_{i}_z", f"lm_{i}_v"])
    columns = ["filename", "label"] + feature_cols

    dataset_rows  = []
    success_count = 0
    total_count   = 0

    print("Starting landmark extraction (mediapipe Tasks API)…")
    landmarker = make_landmarker()

    for pose_dir in sorted(pose_dirs):
        label = pose_dir.name
        print(f"  Processing class: {label}")

        image_files = (list(pose_dir.glob("*.jpg"))
                       + list(pose_dir.glob("*.png"))
                       + list(pose_dir.glob("*.jpeg")))

        for img_path in sorted(image_files):
            total_count += 1
            img_rgb = load_and_resize(str(img_path))
            if img_rgb is None:
                continue

            # Original image
            ok = process_image(landmarker, img_rgb, label, img_path.name, dataset_rows)
            if ok:
                success_count += 1

            # 3 augmented versions
            for aug_idx in range(3):
                aug = augment_image(img_rgb)
                process_image(landmarker, aug, label,
                              f"aug_{aug_idx}_{img_path.name}", dataset_rows)

    landmarker.close()

    print(f"\nDetected pose in {success_count}/{total_count} original images.")
    print(f"Total rows (incl. augmentations): {len(dataset_rows)}")

    df = pd.DataFrame(dataset_rows, columns=columns)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved -> {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
