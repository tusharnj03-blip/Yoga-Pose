"""
pose_score.py
-------------
Computes a geometric alignment "form score" for detected poses
by comparing the user's actual landmark ratios to the ideal
canonical ratios stored here.

Returns a 0-100 score and a list of specific form cues.
"""

import numpy as np

# Landmark indices (MediaPipe)
LM = {
    "nose":       0,
    "l_shoulder": 11, "r_shoulder": 12,
    "l_elbow":    13, "r_elbow":    14,
    "l_wrist":    15, "r_wrist":    16,
    "l_hip":      23, "r_hip":      24,
    "l_knee":     25, "r_knee":     26,
    "l_ankle":    27, "r_ankle":    28,
}


def _pt(lms, name):
    """Return (x, y) for a named landmark from a list of landmark objects."""
    idx = LM[name]
    lm  = lms[idx]
    return np.array([lm.x, lm.y])


def _angle(a, b, c):
    """
    Angle at vertex B formed by points A-B-C (degrees).
    Returns 0-180.
    """
    ba = a - b
    bc = c - b
    cos_a = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0))))


def _dist(a, b):
    return float(np.linalg.norm(a - b))


# ── Per-pose scoring functions ────────────────────────────────────────────────

def score_tree(lms) -> tuple[float, list[str]]:
    cues = []
    scores = []

    # Standing leg should be nearly straight (knee angle ~170-180°)
    hip   = _pt(lms, "l_hip")
    knee  = _pt(lms, "l_knee")
    ankle = _pt(lms, "l_ankle")
    leg_angle = _angle(hip, knee, ankle)
    leg_score = min(100, max(0, (leg_angle - 140) / 40 * 100))
    scores.append(leg_score)
    if leg_angle < 160:
        cues.append("Straighten your standing leg more")

    # Arms should be raised (wrists above shoulders)
    l_wrist    = _pt(lms, "l_wrist")
    r_wrist    = _pt(lms, "r_wrist")
    l_shoulder = _pt(lms, "l_shoulder")
    arm_raise = (l_shoulder[1] - l_wrist[1] + l_shoulder[1] - r_wrist[1]) / 2
    arm_score = min(100, max(0, arm_raise / 0.15 * 100))
    scores.append(arm_score)
    if arm_raise < 0.05:
        cues.append("Raise your arms higher overhead")

    # Right foot should be at knee height (bent leg)
    r_ankle  = _pt(lms, "r_ankle")
    knee_y   = knee[1]
    foot_err = abs(r_ankle[1] - knee_y)
    foot_score = min(100, max(0, (1 - foot_err / 0.15) * 100))
    scores.append(foot_score)
    if foot_err > 0.10:
        cues.append("Place your foot higher on the inner thigh")

    return float(np.mean(scores)), cues


def score_warrior(lms) -> tuple[float, list[str]]:
    cues = []
    scores = []

    # Front knee should be bent (~90°)
    l_hip   = _pt(lms, "l_hip")
    l_knee  = _pt(lms, "l_knee")
    l_ankle = _pt(lms, "l_ankle")
    knee_angle = _angle(l_hip, l_knee, l_ankle)
    knee_score = min(100, max(0, (1 - abs(knee_angle - 90) / 50) * 100))
    scores.append(knee_score)
    if knee_angle > 120:
        cues.append("Bend your front knee deeper toward 90°")
    elif knee_angle < 70:
        cues.append("Straighten your front knee slightly")

    # Arms should be level (same y-coordinate)
    l_wrist = _pt(lms, "l_wrist")
    r_wrist = _pt(lms, "r_wrist")
    arm_level = abs(l_wrist[1] - r_wrist[1])
    arm_score = min(100, max(0, (1 - arm_level / 0.10) * 100))
    scores.append(arm_score)
    if arm_level > 0.06:
        cues.append("Keep both arms at the same height")

    # Wide stance — feet should be far apart
    r_ankle = _pt(lms, "r_ankle")
    stance_w = abs(l_ankle[0] - r_ankle[0])
    stance_score = min(100, max(0, stance_w / 0.35 * 100))
    scores.append(stance_score)
    if stance_w < 0.20:
        cues.append("Widen your stance — step feet further apart")

    return float(np.mean(scores)), cues


def score_downdog(lms) -> tuple[float, list[str]]:
    cues = []
    scores = []

    # Hips should be the highest point
    l_hip      = _pt(lms, "l_hip")
    l_shoulder = _pt(lms, "l_shoulder")
    l_ankle    = _pt(lms, "l_ankle")
    # In image coords: lower y = higher up in the frame
    hip_high = (l_shoulder[1] - l_hip[1]) + (l_ankle[1] - l_hip[1])
    hip_score = min(100, max(0, hip_high / 0.40 * 100))
    scores.append(hip_score)
    if l_hip[1] > l_shoulder[1]:
        cues.append("Push your hips higher toward the ceiling")

    # Arms should be straight (elbow ~170-180°)
    l_elbow = _pt(lms, "l_elbow")
    l_wrist = _pt(lms, "l_wrist")
    arm_angle = _angle(l_shoulder, l_elbow, l_wrist)
    arm_score = min(100, max(0, (arm_angle - 140) / 40 * 100))
    scores.append(arm_score)
    if arm_angle < 155:
        cues.append("Straighten your arms fully — press floor away")

    # Back should form a straight line (shoulder-hip-ankle approx collinear)
    v1 = l_hip - l_shoulder
    v2 = l_ankle - l_hip
    cross = abs(v1[0]*v2[1] - v1[1]*v2[0])
    line_score = min(100, max(0, (1 - cross / 0.05) * 100))
    scores.append(line_score)
    if cross > 0.03:
        cues.append("Lengthen your spine — avoid rounding your back")

    return float(np.mean(scores)), cues


def score_cobra(lms) -> tuple[float, list[str]]:
    cues = []
    scores = []

    # Upper body should be raised (nose above shoulders)
    nose      = _pt(lms, "nose")
    l_shoulder = _pt(lms, "l_shoulder")
    lift = l_shoulder[1] - nose[1]
    lift_score = min(100, max(0, lift / 0.12 * 100))
    scores.append(lift_score)
    if lift < 0.05:
        cues.append("Lift your chest higher — lead with your sternum")

    # Legs should be flat (hips and ankles at similar y)
    l_hip   = _pt(lms, "l_hip")
    l_ankle = _pt(lms, "l_ankle")
    leg_flat = abs(l_hip[1] - l_ankle[1])
    flat_score = min(100, max(0, (1 - abs(leg_flat - 0.20) / 0.20) * 100))
    scores.append(flat_score)

    # Shoulders should be rolled back (shoulders lower than ears)
    l_elbow = _pt(lms, "l_elbow")
    shoulder_back = l_elbow[1] - l_shoulder[1]
    back_score = min(100, max(0, shoulder_back / 0.15 * 100))
    scores.append(back_score)
    if shoulder_back < 0.05:
        cues.append("Roll your shoulders back and down away from your ears")

    return float(np.mean(scores)), cues


def score_chair(lms) -> tuple[float, list[str]]:
    cues = []
    scores = []

    # Knees should be well bent (~90°)
    l_hip   = _pt(lms, "l_hip")
    l_knee  = _pt(lms, "l_knee")
    l_ankle = _pt(lms, "l_ankle")
    knee_angle = _angle(l_hip, l_knee, l_ankle)
    knee_score = min(100, max(0, (1 - abs(knee_angle - 90) / 60) * 100))
    scores.append(knee_score)
    if knee_angle > 130:
        cues.append("Sit deeper — bend your knees toward 90°")

    # Arms should be raised (wrists above shoulders)
    l_wrist    = _pt(lms, "l_wrist")
    l_shoulder = _pt(lms, "l_shoulder")
    arm_raise  = l_shoulder[1] - l_wrist[1]
    arm_score  = min(100, max(0, arm_raise / 0.15 * 100))
    scores.append(arm_score)
    if arm_raise < 0.05:
        cues.append("Raise your arms fully overhead")

    # Torso should be upright (nose over hips)
    nose = _pt(lms, "nose")
    lean = abs(nose[0] - l_hip[0])
    torso_score = min(100, max(0, (1 - lean / 0.15) * 100))
    scores.append(torso_score)
    if lean > 0.08:
        cues.append("Keep your torso upright — don't lean too far forward")

    return float(np.mean(scores)), cues


def score_triangle(lms) -> tuple[float, list[str]]:
    cues = []
    scores = []

    # Wide stance
    l_ankle = _pt(lms, "l_ankle")
    r_ankle = _pt(lms, "r_ankle")
    stance_w = abs(l_ankle[0] - r_ankle[0])
    stance_score = min(100, max(0, stance_w / 0.40 * 100))
    scores.append(stance_score)
    if stance_w < 0.25:
        cues.append("Widen your stance for a stronger base")

    # One arm raised (large y-difference between wrists)
    l_wrist = _pt(lms, "l_wrist")
    r_wrist = _pt(lms, "r_wrist")
    arm_diff = abs(l_wrist[1] - r_wrist[1])
    arm_score = min(100, max(0, arm_diff / 0.40 * 100))
    scores.append(arm_score)
    if arm_diff < 0.20:
        cues.append("Reach one arm higher toward the ceiling")

    # Legs should be straight
    l_hip  = _pt(lms, "l_hip")
    l_knee = _pt(lms, "l_knee")
    leg_angle = _angle(l_hip, l_knee, l_ankle)
    leg_score = min(100, max(0, (leg_angle - 140) / 40 * 100))
    scores.append(leg_score)
    if leg_angle < 155:
        cues.append("Keep both legs straight and strong")

    return float(np.mean(scores)), cues


def score_mountain(lms) -> tuple[float, list[str]]:
    cues = []
    scores = []

    # Feet together (narrow stance)
    l_ankle = _pt(lms, "l_ankle")
    r_ankle = _pt(lms, "r_ankle")
    stance_w = abs(l_ankle[0] - r_ankle[0])
    stance_score = min(100, max(0, (1 - stance_w / 0.15) * 100))
    scores.append(stance_score)
    if stance_w > 0.10:
        cues.append("Bring your feet closer together")

    # Body should be upright (nose over ankles)
    nose = _pt(lms, "nose")
    mid_ankle = (l_ankle + r_ankle) / 2
    align = abs(nose[0] - mid_ankle[0])
    align_score = min(100, max(0, (1 - align / 0.15) * 100))
    scores.append(align_score)
    if align > 0.08:
        cues.append("Stand tall — align your head directly over your feet")

    # Legs straight
    l_hip  = _pt(lms, "l_hip")
    l_knee = _pt(lms, "l_knee")
    leg_angle = _angle(l_hip, l_knee, l_ankle)
    leg_score = min(100, max(0, (leg_angle - 150) / 30 * 100))
    scores.append(leg_score)
    if leg_angle < 160:
        cues.append("Straighten your legs fully — engage your thigh muscles")

    return float(np.mean(scores)), cues


def score_plank(lms) -> tuple[float, list[str]]:
    cues = []
    scores = []

    # Body should be level (shoulders, hips, ankles at similar y-diff)
    l_shoulder = _pt(lms, "l_shoulder")
    l_hip      = _pt(lms, "l_hip")
    l_ankle    = _pt(lms, "l_ankle")
    hip_sag = l_hip[1] - l_shoulder[1]   # positive = hips dropping
    sag_score = min(100, max(0, (1 - abs(hip_sag) / 0.15) * 100))
    scores.append(sag_score)
    if hip_sag > 0.08:
        cues.append("Lift your hips — keep body in a straight line")
    elif hip_sag < -0.08:
        cues.append("Lower your hips — don't pike upward")

    # Arms straight
    l_elbow = _pt(lms, "l_elbow")
    l_wrist = _pt(lms, "l_wrist")
    arm_angle = _angle(l_shoulder, l_elbow, l_wrist)
    arm_score = min(100, max(0, (arm_angle - 140) / 40 * 100))
    scores.append(arm_score)
    if arm_angle < 155:
        cues.append("Straighten your arms — press the floor away")

    # Core engagement check: hip y should be close to shoulder y
    level_diff = abs(l_hip[1] - l_shoulder[1])
    core_score = min(100, max(0, (1 - level_diff / 0.12) * 100))
    scores.append(core_score)

    return float(np.mean(scores)), cues


def score_seated_forward_bend(lms) -> tuple[float, list[str]]:
    cues = []
    scores = []

    # Torso should be horizontal (folded forward — nose near knees)
    nose   = _pt(lms, "nose")
    l_knee = _pt(lms, "l_knee")
    fold   = abs(nose[0] - l_knee[0])   # horizontal distance nose-to-knee
    fold_score = min(100, max(0, (1 - fold / 0.30) * 100))
    scores.append(fold_score)
    if fold > 0.15:
        cues.append("Fold deeper — reach your chest toward your legs")

    # Legs should be straight
    l_hip   = _pt(lms, "l_hip")
    l_ankle = _pt(lms, "l_ankle")
    leg_angle = _angle(l_hip, l_knee, l_ankle)
    leg_score = min(100, max(0, (leg_angle - 140) / 40 * 100))
    scores.append(leg_score)
    if leg_angle < 150:
        cues.append("Straighten your legs — press through your heels")

    # Hands should reach toward feet (wrists near ankles)
    l_wrist = _pt(lms, "l_wrist")
    reach   = abs(l_wrist[0] - l_ankle[0])
    reach_score = min(100, max(0, (1 - reach / 0.20) * 100))
    scores.append(reach_score)
    if reach > 0.10:
        cues.append("Reach further — hold your shins, ankles, or feet")

    return float(np.mean(scores)), cues


# ── Dispatcher ────────────────────────────────────────────────────────────────
SCORERS = {
    "tree":                 score_tree,
    "warrior":              score_warrior,
    "downdog":              score_downdog,
    "cobra":                score_cobra,
    "chair":                score_chair,
    "triangle":             score_triangle,
    "mountain":             score_mountain,
    "plank":                score_plank,
    "seated_forward_bend":  score_seated_forward_bend,
}


def score_pose(pose_label: str, landmarks) -> tuple[float, list[str]]:
    """
    Score a detected pose against its ideal geometry.

    Args:
        pose_label:  Predicted class name (e.g. 'tree').
        landmarks:   List of MediaPipe NormalizedLandmark objects (33 items).

    Returns:
        (score, cues)
            score : float 0-100 — geometric alignment score
            cues  : list[str]  — specific form feedback messages
    """
    scorer = SCORERS.get(pose_label)
    if scorer is None:
        return 75.0, []   # neutral score for unknown pose
    try:
        return scorer(landmarks)
    except Exception:
        return 75.0, []
