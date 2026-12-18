"""
generate_landmark_data.py
--------------------------
Generates synthetic MediaPipe-style pose landmark data DIRECTLY
(bypassing image generation + detection).

Why: MediaPipe's pose detector requires realistic photographs; stick
     figures produce < 30% detection rate. Generating landmarks directly
     gives us full control over quantity, balance, and noise level.

Outputs:  data/yoga_landmarks.csv   (same schema as extract_landmarks.py)

Poses (9 classes):
    tree, warrior, downdog, cobra, chair, triangle,
    mountain, plank, seated_forward_bend

Usage:
    python src/generate_landmark_data.py
"""

import os
import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import pandas as pd
from pathlib import Path

DATA_DIR   = Path("data")
OUTPUT_CSV = DATA_DIR / "yoga_landmarks.csv"
N_SAMPLES  = 400      # per class
NOISE_STD  = 0.015    # landmark jitter (normalised units, ~1.5% of frame)
RNG        = np.random.default_rng(42)


# ── MediaPipe landmark indices ────────────────────────────────────────────────
LM = {
    "nose":       0,
    "l_shoulder": 11, "r_shoulder": 12,
    "l_elbow":    13, "r_elbow":    14,
    "l_wrist":    15, "r_wrist":    16,
    "l_hip":      23, "r_hip":      24,
    "l_knee":     25, "r_knee":     26,
    "l_ankle":    27, "r_ankle":    28,
}

N_LM = 33  # MediaPipe always outputs 33 landmarks


def blank_landmarks() -> np.ndarray:
    """Return a (33, 4) array of zeros — [x, y, z, visibility]."""
    lm = np.zeros((N_LM, 4), dtype=np.float32)
    lm[:, 3] = 0.5   # default visibility
    return lm


def set_lm(lm: np.ndarray, idx: int, x: float, y: float,
           z: float = 0.0, vis: float = 0.9):
    lm[idx] = [x, y, z, vis]


def add_noise(lm: np.ndarray, std: float = NOISE_STD) -> np.ndarray:
    out = lm.copy()
    out[:, :3] += RNG.normal(0, std, size=(N_LM, 3)).astype(np.float32)
    out[:, 0]  = np.clip(out[:, 0], 0.0, 1.0)
    out[:, 1]  = np.clip(out[:, 1], 0.0, 1.0)
    out[:, 3]  = np.clip(out[:, 3] + RNG.normal(0, 0.03, N_LM), 0.2, 1.0)
    return out


# ══════════════════════════════════════════════════════════════════════════════
# ORIGINAL 6 POSES
# ══════════════════════════════════════════════════════════════════════════════

def canonical_tree() -> np.ndarray:
    """
    Tree pose: standing on left leg, right foot on left knee,
    arms raised overhead in prayer.
    """
    lm = blank_landmarks()
    cx = 0.50

    set_lm(lm, LM["nose"],       cx,      0.18)
    set_lm(lm, LM["l_shoulder"], cx-0.07, 0.28)
    set_lm(lm, LM["r_shoulder"], cx+0.07, 0.28)
    set_lm(lm, LM["l_elbow"],    cx-0.05, 0.16)
    set_lm(lm, LM["r_elbow"],    cx+0.05, 0.16)
    set_lm(lm, LM["l_wrist"],    cx-0.02, 0.07)
    set_lm(lm, LM["r_wrist"],    cx+0.02, 0.07)
    set_lm(lm, LM["l_hip"],      cx-0.06, 0.55)
    set_lm(lm, LM["r_hip"],      cx+0.06, 0.55)
    set_lm(lm, LM["l_knee"],     cx-0.06, 0.73)
    set_lm(lm, LM["l_ankle"],    cx-0.06, 0.90)
    set_lm(lm, LM["r_knee"],     cx+0.14, 0.68)
    set_lm(lm, LM["r_ankle"],    cx-0.06, 0.73)
    return lm


def canonical_warrior() -> np.ndarray:
    """
    Warrior II: wide stance, arms extended horizontally, torso upright.
    """
    lm = blank_landmarks()
    cx = 0.50

    set_lm(lm, LM["nose"],       cx,      0.18)
    set_lm(lm, LM["l_shoulder"], cx-0.12, 0.30)
    set_lm(lm, LM["r_shoulder"], cx+0.12, 0.30)
    set_lm(lm, LM["l_elbow"],    cx-0.24, 0.30)
    set_lm(lm, LM["r_elbow"],    cx+0.24, 0.30)
    set_lm(lm, LM["l_wrist"],    cx-0.36, 0.30)
    set_lm(lm, LM["r_wrist"],    cx+0.36, 0.30)
    set_lm(lm, LM["l_hip"],      cx-0.14, 0.55)
    set_lm(lm, LM["r_hip"],      cx+0.14, 0.55)
    set_lm(lm, LM["l_knee"],     cx-0.20, 0.72)
    set_lm(lm, LM["l_ankle"],    cx-0.28, 0.88)
    set_lm(lm, LM["r_knee"],     cx+0.18, 0.70)
    set_lm(lm, LM["r_ankle"],    cx+0.26, 0.88)
    return lm


def canonical_downdog() -> np.ndarray:
    """
    Downward Dog: inverted V, hips high, hands + feet on ground.
    """
    lm = blank_landmarks()
    set_lm(lm, LM["nose"],       0.20, 0.72)
    set_lm(lm, LM["l_shoulder"], 0.24, 0.60)
    set_lm(lm, LM["r_shoulder"], 0.28, 0.60)
    set_lm(lm, LM["l_elbow"],    0.18, 0.75)
    set_lm(lm, LM["r_elbow"],    0.22, 0.75)
    set_lm(lm, LM["l_wrist"],    0.14, 0.88)
    set_lm(lm, LM["r_wrist"],    0.18, 0.88)
    set_lm(lm, LM["l_hip"],      0.47, 0.32)
    set_lm(lm, LM["r_hip"],      0.52, 0.32)
    set_lm(lm, LM["l_knee"],     0.64, 0.58)
    set_lm(lm, LM["r_knee"],     0.68, 0.58)
    set_lm(lm, LM["l_ankle"],    0.76, 0.82)
    set_lm(lm, LM["r_ankle"],    0.80, 0.82)
    return lm


def canonical_cobra() -> np.ndarray:
    """
    Cobra: prone position, upper body raised by arms, legs flat behind.
    """
    lm = blank_landmarks()
    cx = 0.50
    set_lm(lm, LM["nose"],       cx,      0.22)
    set_lm(lm, LM["l_shoulder"], cx-0.08, 0.32)
    set_lm(lm, LM["r_shoulder"], cx+0.08, 0.32)
    set_lm(lm, LM["l_elbow"],    cx-0.10, 0.50)
    set_lm(lm, LM["r_elbow"],    cx+0.10, 0.50)
    set_lm(lm, LM["l_wrist"],    cx-0.12, 0.62)
    set_lm(lm, LM["r_wrist"],    cx+0.12, 0.62)
    set_lm(lm, LM["l_hip"],      cx-0.06, 0.72)
    set_lm(lm, LM["r_hip"],      cx+0.06, 0.72)
    set_lm(lm, LM["l_knee"],     cx-0.05, 0.84)
    set_lm(lm, LM["r_knee"],     cx+0.05, 0.84)
    set_lm(lm, LM["l_ankle"],    cx-0.05, 0.94)
    set_lm(lm, LM["r_ankle"],    cx+0.05, 0.94)
    return lm


def canonical_chair() -> np.ndarray:
    """
    Chair pose: deep knee bend (like sitting), arms raised overhead.
    """
    lm = blank_landmarks()
    cx = 0.50
    set_lm(lm, LM["nose"],       cx,      0.14)
    set_lm(lm, LM["l_shoulder"], cx-0.08, 0.26)
    set_lm(lm, LM["r_shoulder"], cx+0.08, 0.26)
    set_lm(lm, LM["l_elbow"],    cx-0.09, 0.14)
    set_lm(lm, LM["r_elbow"],    cx+0.09, 0.14)
    set_lm(lm, LM["l_wrist"],    cx-0.07, 0.05)
    set_lm(lm, LM["r_wrist"],    cx+0.07, 0.05)
    set_lm(lm, LM["l_hip"],      cx-0.08, 0.55)
    set_lm(lm, LM["r_hip"],      cx+0.08, 0.55)
    set_lm(lm, LM["l_knee"],     cx-0.12, 0.74)
    set_lm(lm, LM["r_knee"],     cx+0.12, 0.74)
    set_lm(lm, LM["l_ankle"],    cx-0.07, 0.88)
    set_lm(lm, LM["r_ankle"],    cx+0.07, 0.88)
    return lm


def canonical_triangle() -> np.ndarray:
    """
    Triangle: wide stance, torso tilted sideways, one arm down / one arm up.
    """
    lm = blank_landmarks()
    set_lm(lm, LM["nose"],       0.32, 0.38)
    set_lm(lm, LM["l_shoulder"], 0.36, 0.45)
    set_lm(lm, LM["r_shoulder"], 0.52, 0.38)
    set_lm(lm, LM["l_elbow"],    0.28, 0.58)
    set_lm(lm, LM["l_wrist"],    0.20, 0.76)
    set_lm(lm, LM["r_elbow"],    0.58, 0.26)
    set_lm(lm, LM["r_wrist"],    0.62, 0.14)
    set_lm(lm, LM["l_hip"],      0.38, 0.62)
    set_lm(lm, LM["r_hip"],      0.54, 0.58)
    set_lm(lm, LM["l_knee"],     0.28, 0.76)
    set_lm(lm, LM["l_ankle"],    0.20, 0.90)
    set_lm(lm, LM["r_knee"],     0.66, 0.72)
    set_lm(lm, LM["r_ankle"],    0.76, 0.88)
    return lm


# ══════════════════════════════════════════════════════════════════════════════
# NEW POSES (3 additions → 9 classes total)
# ══════════════════════════════════════════════════════════════════════════════

def canonical_mountain() -> np.ndarray:
    """
    Mountain Pose (Tadasana): standing tall, feet together, arms at sides,
    body in one straight vertical line.
    Key signature: very upright torso, arms close to body,
    feet & knees together (narrow stance).
    """
    lm = blank_landmarks()
    cx = 0.50

    set_lm(lm, LM["nose"],       cx,      0.12)
    set_lm(lm, LM["l_shoulder"], cx-0.07, 0.26)
    set_lm(lm, LM["r_shoulder"], cx+0.07, 0.26)
    # Arms hang straight down, close to sides
    set_lm(lm, LM["l_elbow"],    cx-0.10, 0.46)
    set_lm(lm, LM["r_elbow"],    cx+0.10, 0.46)
    set_lm(lm, LM["l_wrist"],    cx-0.11, 0.62)
    set_lm(lm, LM["r_wrist"],    cx+0.11, 0.62)
    # Narrow hips (feet together)
    set_lm(lm, LM["l_hip"],      cx-0.05, 0.54)
    set_lm(lm, LM["r_hip"],      cx+0.05, 0.54)
    # Straight legs, feet together
    set_lm(lm, LM["l_knee"],     cx-0.05, 0.72)
    set_lm(lm, LM["r_knee"],     cx+0.05, 0.72)
    set_lm(lm, LM["l_ankle"],    cx-0.04, 0.90)
    set_lm(lm, LM["r_ankle"],    cx+0.04, 0.90)
    return lm


def canonical_plank() -> np.ndarray:
    """
    Plank Pose: body in a straight horizontal line, arms straight,
    supported on hands and toes. Body is nearly horizontal.
    Key signature: shoulders directly over wrists (high y-value ~0.5),
    hips level with shoulders, legs straight behind.
    """
    lm = blank_landmarks()

    # Horizontal body — shoulders on left side, feet on right side
    set_lm(lm, LM["nose"],       0.15, 0.42)
    set_lm(lm, LM["l_shoulder"], 0.22, 0.48)
    set_lm(lm, LM["r_shoulder"], 0.26, 0.48)
    # Arms straight down to wrists (supporting weight)
    set_lm(lm, LM["l_elbow"],    0.22, 0.62)
    set_lm(lm, LM["r_elbow"],    0.26, 0.62)
    set_lm(lm, LM["l_wrist"],    0.22, 0.74)
    set_lm(lm, LM["r_wrist"],    0.26, 0.74)
    # Hips level — same height as shoulders
    set_lm(lm, LM["l_hip"],      0.54, 0.50)
    set_lm(lm, LM["r_hip"],      0.58, 0.50)
    # Legs straight, angled down to toes
    set_lm(lm, LM["l_knee"],     0.70, 0.54)
    set_lm(lm, LM["r_knee"],     0.74, 0.54)
    set_lm(lm, LM["l_ankle"],    0.82, 0.60)
    set_lm(lm, LM["r_ankle"],    0.86, 0.60)
    return lm


def canonical_seated_forward_bend() -> np.ndarray:
    """
    Seated Forward Bend (Paschimottanasana): seated, legs straight out in front,
    torso folded forward over legs, hands reaching toward feet.
    Key signature: torso nearly horizontal/low, hips high (seated base),
    knees straight, hands near ankles/feet.
    """
    lm = blank_landmarks()

    # Torso folded forward from hips — body is horizontal/low
    # Head reaching toward knees
    set_lm(lm, LM["nose"],       0.68, 0.62)
    set_lm(lm, LM["l_shoulder"], 0.52, 0.52)
    set_lm(lm, LM["r_shoulder"], 0.56, 0.52)
    # Arms reaching forward along legs
    set_lm(lm, LM["l_elbow"],    0.66, 0.56)
    set_lm(lm, LM["r_elbow"],    0.70, 0.56)
    set_lm(lm, LM["l_wrist"],    0.80, 0.60)
    set_lm(lm, LM["r_wrist"],    0.84, 0.60)
    # Hips are the pivot — sitting on the ground
    set_lm(lm, LM["l_hip"],      0.36, 0.72)
    set_lm(lm, LM["r_hip"],      0.40, 0.72)
    # Legs flat and straight
    set_lm(lm, LM["l_knee"],     0.58, 0.76)
    set_lm(lm, LM["r_knee"],     0.62, 0.76)
    set_lm(lm, LM["l_ankle"],    0.80, 0.80)
    set_lm(lm, LM["r_ankle"],    0.84, 0.80)
    return lm


# ── Pose registry ─────────────────────────────────────────────────────────────
POSES = {
    # Original 6
    "tree":                  canonical_tree,
    "warrior":               canonical_warrior,
    "downdog":               canonical_downdog,
    "cobra":                 canonical_cobra,
    "chair":                 canonical_chair,
    "triangle":              canonical_triangle,
    # New 3
    "mountain":              canonical_mountain,
    "plank":                 canonical_plank,
    "seated_forward_bend":   canonical_seated_forward_bend,
}


def lm_to_row(lm: np.ndarray) -> list:
    """Flatten (33, 4) -> 132-element list."""
    return lm.flatten().tolist()


def main():
    DATA_DIR.mkdir(exist_ok=True)

    feature_cols = []
    for i in range(N_LM):
        feature_cols.extend([f"lm_{i}_x", f"lm_{i}_y", f"lm_{i}_z", f"lm_{i}_v"])
    columns = ["filename", "label"] + feature_cols

    rows = []
    for pose_name, canon_fn in POSES.items():
        base = canon_fn()
        for i in range(N_SAMPLES):
            std = RNG.uniform(0.008, 0.025)

            lm = add_noise(base, std)

            # Random horizontal flip ~50 %
            if RNG.random() < 0.5:
                lm[:, 0] = 1.0 - lm[:, 0]

            # Random body scale
            scale = RNG.uniform(0.85, 1.10)
            cx, cy = lm[:, 0].mean(), lm[:, 1].mean()
            lm[:, 0] = np.clip((lm[:, 0] - cx) * scale + cx, 0, 1)
            lm[:, 1] = np.clip((lm[:, 1] - cy) * scale + cy, 0, 1)

            # Random translation
            lm[:, 0] = np.clip(lm[:, 0] + RNG.uniform(-0.05, 0.05), 0, 1)
            lm[:, 1] = np.clip(lm[:, 1] + RNG.uniform(-0.05, 0.05), 0, 1)

            rows.append([f"synth_{pose_name}_{i:04d}", pose_name] + lm_to_row(lm))

        print(f"  Generated {N_SAMPLES} samples for '{pose_name}'")

    df = pd.DataFrame(rows, columns=columns)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nTotal samples : {len(df)}")
    print(f"Class distribution:\n{df['label'].value_counts().to_string()}")
    print(f"\nSaved → {OUTPUT_CSV}")


if __name__ == "__main__":
    print(f"Generating {N_SAMPLES} synthetic landmark samples per class "
          f"({len(POSES)} poses = {N_SAMPLES * len(POSES):,} total)…")
    main()
    print("Done.")
