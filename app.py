"""
app.py  —  Yoga Pose AI  |  Streamlit Web Demo  (v2)
-----------------------------------------------------
Four tabs:
  1. Upload Image   → predict pose + confidence bars + skeleton overlay
  2. Webcam Capture → single-shot webcam frame → predict
  3. Pose Guide     → reference gallery with coaching tips
  4. Analytics      → session history + model training plots

Run:
    streamlit run app.py
"""

import io
import sys
import time
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
import streamlit as st
from PIL import Image

# ── add src/ to path so we can import pose_score ─────────────────────────────
sys.path.insert(0, str(Path(__file__).parent / "src"))
from pose_score import score_pose

# ── page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="Yoga Pose AI",
    page_icon="🧘",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── paths ────────────────────────────────────────────────────────────────────
DATA_DIR   = Path("data")
MODEL_PATH = DATA_DIR / "yoga_model.h5"
LABEL_PATH = DATA_DIR / "label_encoder.npy"
MP_MODEL   = DATA_DIR / "pose_landmarker.task"
HIST_PNG   = DATA_DIR / "training_history.png"
CM_PNG     = DATA_DIR / "confusion_matrix.png"

# ── pose metadata ─────────────────────────────────────────────────────────────
POSE_INFO = {
    "tree": {
        "emoji": "🌳",
        "color": "#e94560",
        "desc": "Standing balance — one foot on inner thigh, arms in prayer",
        "tips": [
            "Root your standing foot firmly into the ground",
            "Fix your gaze (drishti) on a still point ahead",
            "Press your raised foot into your inner thigh",
            "Lengthen through the crown of your head",
            "Engage your core for balance stability",
        ],
        "benefits": "Improves balance, strengthens thighs & ankles, opens hips",
        "difficulty": "⭐⭐",
    },
    "warrior": {
        "emoji": "⚔️",
        "color": "#f5a623",
        "desc": "Wide stance, arms extended horizontally, gaze forward",
        "tips": [
            "Keep your front knee directly over your ankle",
            "Extend your arms strongly through your fingertips",
            "Keep your torso upright and shoulders relaxed",
            "Ground your back foot at a 90° angle",
            "Breathe steadily and hold for 5+ breaths",
        ],
        "benefits": "Strengthens legs & arms, opens hips & chest, builds endurance",
        "difficulty": "⭐⭐",
    },
    "downdog": {
        "emoji": "🐕",
        "color": "#7ed321",
        "desc": "Inverted V — hips high, hands and feet on ground",
        "tips": [
            "Press all four corners of your palms into the mat",
            "Straighten your legs while pushing hips up and back",
            "Lengthen your spine — avoid rounding your back",
            "Keep your neck neutral, ears between your arms",
            "Work toward pressing your heels toward the floor",
        ],
        "benefits": "Full body stretch, strengthens arms & legs, energises the body",
        "difficulty": "⭐",
    },
    "cobra": {
        "emoji": "🐍",
        "color": "#50e3c2",
        "desc": "Prone — upper body raised by arms, legs flat behind",
        "tips": [
            "Keep your elbows slightly bent, don't lock them",
            "Roll your shoulders back and down",
            "Press the tops of your feet into the mat",
            "Engage your glutes lightly to protect your lower back",
            "Lift from your chest, not just your lower back",
        ],
        "benefits": "Opens chest & shoulders, strengthens spine, relieves back pain",
        "difficulty": "⭐",
    },
    "chair": {
        "emoji": "🪑",
        "color": "#bd10e0",
        "desc": "Deep knee bend as if sitting, arms raised overhead",
        "tips": [
            "Keep your weight in your heels — lift your toes if needed",
            "Keep knees tracking over your toes",
            "Raise your arms alongside your ears, shoulder-width apart",
            "Engage your core and tuck your tailbone slightly",
            "Aim for thighs parallel to the ground",
        ],
        "benefits": "Strengthens thighs, glutes & ankles, builds lower body power",
        "difficulty": "⭐⭐⭐",
    },
    "triangle": {
        "emoji": "🔺",
        "color": "#4a90e2",
        "desc": "Wide stance, torso tilted sideways, one arm down / one up",
        "tips": [
            "Keep both legs straight and strong",
            "Reach your top arm toward the ceiling",
            "Stack your hips over your ankles",
            "Open your chest toward the ceiling, not the floor",
            "Let your gaze follow your top hand",
        ],
        "benefits": "Stretches hips, hamstrings & spine, improves balance & digestion",
        "difficulty": "⭐⭐",
    },
    # ── New poses ──────────────────────────────────────────────────────────────
    "mountain": {
        "emoji": "🏔️",
        "color": "#a8edea",
        "desc": "Standing tall, feet together, arms at sides — the foundation of all standing poses",
        "tips": [
            "Press all four corners of both feet into the ground",
            "Engage your thigh muscles and lift your kneecaps",
            "Keep your tailbone pointing down, not tucked or arched",
            "Open your chest and roll shoulders back and down",
            "Breathe deeply — this deceptively active pose builds body awareness",
        ],
        "benefits": "Improves posture, body awareness & focus; strengthens legs & core",
        "difficulty": "⭐",
    },
    "plank": {
        "emoji": "🪵",
        "color": "#ff6b6b",
        "desc": "Body in a straight horizontal line, supported on hands and toes",
        "tips": [
            "Keep your wrists directly below your shoulders",
            "Press the floor away — don't sink into your shoulders",
            "Keep your body in one straight line from head to heels",
            "Engage your core strongly — resist letting hips sag or rise",
            "Breathe steadily; hold for 20–60 seconds to build strength",
        ],
        "benefits": "Builds core, arm & shoulder strength; improves stability & posture",
        "difficulty": "⭐⭐",
    },
    "seated_forward_bend": {
        "emoji": "🙇",
        "color": "#c3f584",
        "desc": "Seated, legs straight, torso folded forward over legs",
        "tips": [
            "Sit on a folded blanket to tilt your pelvis forward",
            "Lead with your chest, not your forehead",
            "Keep your feet flexed — press through your heels",
            "Hold your feet, ankles, or shins — wherever you can reach",
            "Breathe into your lower back to deepen the stretch",
        ],
        "benefits": "Stretches hamstrings, spine & shoulders; calms the nervous system",
        "difficulty": "⭐⭐",
    },
}

# ── MediaPipe skeleton connections ────────────────────────────────────────────
CONNECTIONS = [
    (11,12),(11,13),(13,15),(12,14),(14,16),
    (11,23),(12,24),(23,24),
    (23,25),(25,27),(24,26),(26,28),
    (0,11),(0,12),
    (27,29),(28,30),(29,31),(30,32),
    (15,17),(15,19),(16,18),(16,20),
]

# ── session state init ────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []   # list of dicts: {pose, conf, ts, source}
if "total_scans" not in st.session_state:
    st.session_state.total_scans = 0


# ── cached loaders ────────────────────────────────────────────────────────────
@st.cache_resource
def load_model_and_labels():
    import tensorflow as tf
    if not MODEL_PATH.exists() or not LABEL_PATH.exists():
        return None, None
    model  = tf.keras.models.load_model(str(MODEL_PATH))
    labels = np.load(str(LABEL_PATH), allow_pickle=True)
    return model, labels


@st.cache_resource
def load_landmarker():
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    if not MP_MODEL.exists():
        return None
    base = mp_python.BaseOptions(model_asset_path=str(MP_MODEL))
    opts = mp_vision.PoseLandmarkerOptions(
        base_options=base,
        running_mode=mp_vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.3,
        min_pose_presence_confidence=0.3,
    )
    return mp_vision.PoseLandmarker.create_from_options(opts)


# ── helper functions ──────────────────────────────────────────────────────────
def get_features(pose_landmarks) -> np.ndarray:
    feats = []
    for lm in pose_landmarks:
        feats.extend([lm.x, lm.y, lm.z, lm.visibility])
    return np.array(feats, dtype=np.float32)


def draw_skeleton(img_bgr: np.ndarray, landmarks) -> np.ndarray:
    out = img_bgr.copy()
    h, w = out.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in CONNECTIONS:
        if a < len(pts) and b < len(pts):
            cv2.line(out, pts[a], pts[b], (96, 215, 233), 2, cv2.LINE_AA)
    for pt in pts:
        cv2.circle(out, pt, 5, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(out, pt, 5, (96, 215, 233), 1, cv2.LINE_AA)
    return out


def predict_image(img_rgb: np.ndarray, model, labels, landmarker):
    import mediapipe as mp
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
    result = landmarker.detect(mp_img)
    if not result.pose_landmarks:
        return None, None, None
    feats      = get_features(result.pose_landmarks[0]).reshape(1, -1)
    probs      = model.predict(feats, verbose=0)[0]
    pred_label = labels[int(np.argmax(probs))]
    return pred_label, probs, result.pose_landmarks[0]


def record_result(pose: str, conf: float, source: str, score: float = 0.0):
    st.session_state.total_scans += 1
    st.session_state.history.append({
        "pose":   pose,
        "conf":   conf,
        "score":  score,
        "ts":     datetime.now().strftime("%H:%M:%S"),
        "source": source,
    })


def render_result_card(pred_label, probs, labels, pose_lms, img_bgr, img_rgb):
    """Render the full prediction result section including form score."""
    info = POSE_INFO.get(pred_label, {"emoji": "?", "color": "#fff", "desc": "", "tips": [], "benefits": "", "difficulty": ""})
    conf = float(probs.max())

    # ── Compute geometric form score
    form_score, form_cues = (0.0, []) if pose_lms is None else score_pose(pred_label, pose_lms)

    # ── Score colour
    if form_score >= 80:
        score_color, score_label = "#7ed321", "Excellent form!"
    elif form_score >= 60:
        score_color, score_label = "#f5a623", "Good — keep refining"
    else:
        score_color, score_label = "#e94560", "Focus on alignment"

    # ── Result card
    st.markdown(
        f"""
        <div class="result-card" style="border-color:{info['color']}40;">
          <div style="font-size:3.5rem;text-align:center;margin-bottom:4px">{info['emoji']}</div>
          <h2 style="text-align:center;color:{info['color']};margin:0;font-size:2rem;
                     letter-spacing:3px;text-transform:uppercase;">{pred_label}</h2>
          <p style="text-align:center;color:#aaa;margin:6px 0 0">{info['desc']}</p>
          <div style="display:flex;justify-content:center;gap:2rem;margin-top:16px;">
            <div style="text-align:center">
              <div style="font-size:2rem;font-weight:800;color:white">{conf*100:.1f}%</div>
              <div style="color:#888;font-size:0.8rem">confidence</div>
            </div>
            <div style="width:1px;background:rgba(255,255,255,0.1)"></div>
            <div style="text-align:center">
              <div style="font-size:2rem;font-weight:800;color:{score_color}">{form_score:.0f}</div>
              <div style="color:#888;font-size:0.8rem">form score</div>
            </div>
          </div>
          <div style="margin-top:12px;">
            <div style="background:#1e1e3a;border-radius:8px;height:8px;overflow:hidden;">
              <div style="width:{form_score:.0f}%;height:100%;background:linear-gradient(90deg,{score_color}88,{score_color});border-radius:8px;"></div>
            </div>
            <p style="text-align:center;color:{score_color};font-size:0.82rem;margin:6px 0 0">{score_label}</p>
          </div>
          <div style="text-align:center;margin-top:6px;font-size:0.85rem;color:#888;">
            Difficulty: {info.get('difficulty','?')}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Form correction cues (from scorer)
    all_cues = form_cues + info.get("tips", [])
    if all_cues:
        st.markdown("#### 💡 Form Feedback & Tips")
        for cue in all_cues[:6]:
            is_correction = cue in form_cues
            icon  = "⚠️" if is_correction else "▸"
            color = "#f5a623" if is_correction else info["color"]
            st.markdown(
                f'<div style="display:flex;gap:8px;margin-bottom:6px;">'  
                f'<span style="color:{color};flex-shrink:0">{icon}</span>'  
                f'<span style="color:#ccc;font-size:0.9rem">{cue}</span></div>',
                unsafe_allow_html=True,
            )
        st.markdown(
            f'<p style="color:#888;font-size:0.85rem;margin-top:8px;">'
            f'<b style="color:{info["color"]}">Benefits:</b> {info.get("benefits","")}</p>',
            unsafe_allow_html=True,
        )

    # ── Confidence bars
    st.markdown("#### 📊 All Pose Confidences")
    sorted_idx = np.argsort(probs)[::-1]
    for i in sorted_idx:
        lbl  = labels[i]
        prob = float(probs[i])
        pi   = POSE_INFO.get(lbl, {"emoji": "?", "color": "#888"})
        is_top = (lbl == pred_label)
        bar_color = pi["color"] if is_top else "#444"
        st.markdown(
            f"""
            <div style="display:flex;align-items:center;gap:10px;margin-bottom:8px;">
              <span style="width:120px;font-size:0.82rem;color:{'white' if is_top else '#aaa'};
                           font-weight:{'700' if is_top else '400'}">
                {pi['emoji']} {lbl}
              </span>
              <div style="flex:1;background:#1e1e3a;border-radius:6px;height:14px;overflow:hidden;">
                <div style="width:{prob*100:.1f}%;background:{bar_color};height:100%;
                             border-radius:6px;"></div>
              </div>
              <span style="width:48px;text-align:right;font-size:0.82rem;
                           color:{'white' if is_top else '#888'};">{prob*100:.1f}%</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ── Skeleton overlay
    if pose_lms and img_bgr is not None:
        skel_bgr = draw_skeleton(img_bgr, pose_lms)
        skel_rgb = cv2.cvtColor(skel_bgr, cv2.COLOR_BGR2RGB)
        st.markdown("#### 🦴 Skeleton Overlay")
        st.image(skel_rgb, width='stretch')

    return form_score


# ── custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

* { font-family: 'Inter', sans-serif !important; }

[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0a0a1a 0%, #0f0c29 40%, #1a0533 100%);
    min-height: 100vh;
}
[data-testid="stSidebar"] {
    background: rgba(10, 8, 30, 0.95) !important;
    border-right: 1px solid rgba(96,215,233,0.15);
}
[data-testid="stSidebar"] * { color: #ccc; }

h1 { color: #e8e8ff !important; font-weight: 800 !important; letter-spacing: -0.5px; }
h2, h3 { color: #96d5e9 !important; }
h4 { color: #d0d0ff !important; }

/* Tabs */
[data-testid="stTabs"] [data-baseweb="tab-list"] {
    background: rgba(255,255,255,0.04);
    border-radius: 12px;
    padding: 4px;
    gap: 4px;
    border: 1px solid rgba(255,255,255,0.08);
}
[data-testid="stTabs"] [data-baseweb="tab"] {
    background: transparent;
    border-radius: 8px;
    color: #aaa !important;
    padding: 8px 18px;
    font-weight: 500;
    transition: all 0.2s;
}
[data-testid="stTabs"] [aria-selected="true"] {
    background: linear-gradient(135deg, #e94560, #6a11cb) !important;
    color: white !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #e94560, #6a11cb);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.6rem 2rem;
    font-weight: 700;
    font-size: 0.95rem;
    letter-spacing: 0.5px;
    transition: transform 0.15s, box-shadow 0.15s;
    width: 100%;
}
.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 25px rgba(233,69,96,0.45);
}

/* Cards */
.result-card {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(96,215,233,0.25);
    border-radius: 20px;
    padding: 1.8rem;
    margin-top: 1rem;
    backdrop-filter: blur(12px);
    transition: all 0.3s ease;
}
.result-card:hover {
    background: rgba(255,255,255,0.07);
    transform: translateY(-2px);
}
.tips-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 14px;
    padding: 1.2rem 1.4rem;
    margin-top: 0.5rem;
}
.pose-ref-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.10);
    border-radius: 16px;
    padding: 1.4rem;
    transition: all 0.2s ease;
}
.pose-ref-card:hover {
    background: rgba(255,255,255,0.07);
    border-color: rgba(96,215,233,0.35);
    transform: translateY(-3px);
}
.stat-card {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.10);
    border-radius: 14px;
    padding: 1.2rem;
    text-align: center;
}
.history-row {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 10px;
    padding: 0.7rem 1rem;
    margin-bottom: 8px;
    display: flex;
    align-items: center;
    gap: 12px;
}

/* Progress bars */
.stProgress > div > div > div > div {
    background: linear-gradient(90deg, #e94560, #6a11cb) !important;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: rgba(255,255,255,0.03);
    border: 2px dashed rgba(96,215,233,0.3);
    border-radius: 16px;
    padding: 1rem;
    transition: border-color 0.2s;
}
[data-testid="stFileUploader"]:hover {
    border-color: rgba(96,215,233,0.6);
}

/* Metrics */
[data-testid="stMetric"] {
    background: rgba(255,255,255,0.04);
    border-radius: 12px;
    padding: 0.8rem 1rem;
    border: 1px solid rgba(255,255,255,0.08);
}
[data-testid="stMetricValue"] { color: #e8e8ff !important; font-weight: 800 !important; }
[data-testid="stMetricLabel"] { color: #aaa !important; }

/* Spinner */
[data-testid="stSpinner"] { color: #96d5e9 !important; }

/* Divider */
hr { border-color: rgba(255,255,255,0.08) !important; }

/* Hide Streamlit branding */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ── sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        """
        <div style="text-align:center;padding:1rem 0 0.5rem;">
          <div style="font-size:3rem">🧘</div>
          <h2 style="color:#e8e8ff;margin:0;font-size:1.4rem;font-weight:800;">Yoga Pose AI</h2>
          <p style="color:#888;font-size:0.8rem;margin:4px 0 0;">Powered by MediaPipe + TensorFlow</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")

    st.markdown("##### 🎯 Supported Poses")
    for name, info in POSE_INFO.items():
        st.markdown(
            f"""
            <div style="display:flex;align-items:center;gap:10px;padding:6px 0;
                        border-bottom:1px solid rgba(255,255,255,0.05);">
              <span style="font-size:1.3em">{info['emoji']}</span>
              <div>
                <b style="color:{info['color']}">{name.capitalize()}</b>
                <div style="color:#777;font-size:0.72rem">{info['difficulty']}</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # Session stats in sidebar
    total = st.session_state.total_scans
    st.markdown("##### 📈 Session Stats")
    col_a, col_b = st.columns(2)
    col_a.metric("Scans", total)

    if st.session_state.history:
        most_common = max(
            set(h["pose"] for h in st.session_state.history),
            key=lambda p: sum(1 for h in st.session_state.history if h["pose"] == p),
        )
        pi = POSE_INFO.get(most_common, {"emoji": "?"})
        col_b.metric("Top Pose", f"{pi['emoji']} {most_common.capitalize()}")

    st.markdown("---")
    st.markdown(
        """
        <div style="color:#555;font-size:0.75rem;text-align:center;">
          MLP · 132 landmarks · 9 classes<br>
          Synthetic + augmented training data
        </div>
        """,
        unsafe_allow_html=True,
    )


# ── load resources ─────────────────────────────────────────────────────────────
model, labels = load_model_and_labels()
landmarker    = load_landmarker()

if model is None or landmarker is None:
    st.error(
        "⚠️ Model or MediaPipe landmarker not found. "
        "Run `python run_pipeline.py` first to train the model."
    )
    st.stop()

# ── header ────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div style="padding: 1.5rem 0 1rem;">
      <h1 style="margin:0;font-size:2.6rem;">🧘 Yoga Pose AI</h1>
      <p style="color:#888;font-size:1.05rem;margin-top:6px;">
        Upload a photo or capture a webcam snapshot for instant pose classification
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📷  Upload Image", "📸  Webcam Capture", "📚  Pose Guide", "🧘  Yoga Flows", "📊  Analytics"]
)


# ═══════════════════════════════════════════════════════════════
# TAB 1 — UPLOAD IMAGE
# ═══════════════════════════════════════════════════════════════
with tab1:
    st.markdown("#### Drop a yoga image to classify the pose instantly")

    uploaded = st.file_uploader(
        "Upload image",
        type=["jpg", "jpeg", "png", "webp"],
        label_visibility="collapsed",
    )

    if uploaded:
        pil_img = Image.open(uploaded).convert("RGB")
        img_rgb = np.array(pil_img)
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

        col_img, col_res = st.columns([1, 1], gap="large")

        with col_img:
            st.markdown("#### Input Image")
            st.image(pil_img, width='stretch')

        with st.spinner("🔍 Detecting pose landmarks…"):
            pred_label, probs, pose_lms = predict_image(img_rgb, model, labels, landmarker)

        with col_res:
            if pred_label is None:
                st.markdown(
                    """
                    <div class="result-card" style="border-color:rgba(255,100,100,0.4);">
                      <div style="text-align:center;font-size:2.5rem">🚫</div>
                      <h3 style="text-align:center;color:#e94560;">No Pose Detected</h3>
                      <p style="text-align:center;color:#888;font-size:0.9rem;">
                        Try a clearer full-body photo with good lighting.<br>
                        Make sure your whole body is visible in the frame.
                      </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                fs = render_result_card(pred_label, probs, labels, pose_lms, img_bgr, img_rgb)
                record_result(pred_label, float(probs.max()), "upload", fs)


# ═══════════════════════════════════════════════════════════════
# TAB 2 — WEBCAM CAPTURE
# ═══════════════════════════════════════════════════════════════
with tab2:
    st.markdown("#### Strike a pose and capture a snapshot from your webcam")

    col_btn, col_info = st.columns([1, 2])
    with col_btn:
        capture = st.button("📸 Capture from Webcam", key="capture_btn")
    with col_info:
        st.markdown(
            '<p style="color:#888;font-size:0.9rem;padding-top:10px;">'
            'Make sure your full body is visible in the camera frame.</p>',
            unsafe_allow_html=True,
        )

    if capture:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("⚠️ Could not open webcam. Make sure a camera is connected.")
        else:
            ret, frame = cap.read()
            cap.release()

            if ret:
                img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                col_img2, col_res2 = st.columns([1, 1], gap="large")

                with col_img2:
                    st.markdown("#### Captured Frame")
                    st.image(img_rgb, width='stretch')

                with st.spinner("🔍 Detecting pose landmarks…"):
                    pred_label, probs, pose_lms = predict_image(img_rgb, model, labels, landmarker)

                with col_res2:
                    if pred_label is None:
                        st.markdown(
                            """
                            <div class="result-card" style="border-color:rgba(255,100,100,0.4);">
                              <div style="text-align:center;font-size:2.5rem">🚫</div>
                              <h3 style="text-align:center;color:#e94560;">No Pose Detected</h3>
                              <p style="text-align:center;color:#888;font-size:0.9rem;">
                                Stand further back so your full body is visible.
                              </p>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    else:
                        fs = render_result_card(pred_label, probs, labels, pose_lms, frame, img_rgb)
                        record_result(pred_label, float(probs.max()), "webcam", fs)
            else:
                st.error("⚠️ Failed to capture frame from webcam.")


# ═══════════════════════════════════════════════════════════════
# TAB 3 — POSE GUIDE
# ═══════════════════════════════════════════════════════════════
with tab3:
    st.markdown("#### 📚 Pose Reference Guide — All 9 Supported Poses")
    st.markdown(
        '<p style="color:#888;margin-bottom:1.5rem;">'
        'Explore tips, benefits and difficulty for each pose. '
        'Click any card to expand the full coaching guide.</p>',
        unsafe_allow_html=True,
    )

    for row_start in range(0, len(POSE_INFO), 3):
        cols = st.columns(3, gap="medium")
        for col_idx, (pose_name, info) in enumerate(
            list(POSE_INFO.items())[row_start : row_start + 3]
        ):
            display_name = pose_name.replace("_", " ").title()
            with cols[col_idx]:
                # Rich card header always visible
                st.markdown(
                    f"""
                    <div style="background:linear-gradient(135deg,{info['color']}18,{info['color']}06);
                                border:1px solid {info['color']}44;
                                border-radius:14px;padding:16px 16px 12px;
                                margin-bottom:4px;">
                      <div style="display:flex;align-items:center;gap:10px;margin-bottom:8px;">
                        <span style="font-size:2rem;">{info['emoji']}</span>
                        <div>
                          <div style="font-weight:700;color:white;font-size:1rem;">{display_name}</div>
                          <div style="color:{info['color']};font-size:0.75rem;font-weight:600;">
                            {info['difficulty']} &nbsp;&middot;&nbsp;
                            <span style="color:#888;font-weight:400;">{info.get('benefits','').split(';')[0]}</span>
                          </div>
                        </div>
                      </div>
                      <p style="color:#aaa;font-size:0.83rem;margin:0;line-height:1.45;">{info['desc']}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                # Collapsible detail panel
                with st.expander("Show tips & benefits", expanded=False):
                    for tip in info["tips"]:
                        st.markdown(
                            f'<div style="display:flex;gap:8px;margin-bottom:6px;">'
                            f'<span style="color:{info["color"]};flex-shrink:0;">&#9656;</span>'
                            f'<span style="color:#ccc;font-size:0.88rem;">{tip}</span></div>',
                            unsafe_allow_html=True,
                        )
                    st.markdown(
                        f'<div style="margin-top:10px;padding:10px;'
                        f'background:rgba(255,255,255,0.04);border-radius:8px;">'
                        f'<b style="color:{info["color"]}">Benefits:</b> '
                        f'<span style="color:#aaa;font-size:0.86rem;">{info["benefits"]}</span>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

    st.markdown("---")
    diff_cols = st.columns(3)
    for col, (stars, label, color) in zip(diff_cols, [
        ("⭐",       "Beginner",     "#7ed321"),
        ("⭐⭐",     "Intermediate", "#f5a623"),
        ("⭐⭐⭐",   "Advanced",     "#e94560"),
    ]):
        col.markdown(
            f'<div style="text-align:center;padding:10px;background:rgba(255,255,255,0.04);'
            f'border-radius:10px;">'
            f'<div style="font-size:1.1rem;">{stars}</div>'
            f'<div style="color:{color};font-weight:600;font-size:0.85rem;">{label}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )


# ═══════════════════════════════════════════════════════════════
# TAB 4 — YOGA FLOWS
# ═══════════════════════════════════════════════════════════════
with tab4:
    st.markdown("#### 🧘 Yoga Flow Sequences")
    st.markdown(
        '<p style="color:#888;margin-bottom:1.5rem;">'
        'Curated pose sequences to build strength, flexibility, and mindfulness. '
        'Follow each flow at your own pace.</p>',
        unsafe_allow_html=True,
    )

    FLOWS = [
        {
            "name": "Morning Wake-Up",
            "emoji": "☀️",
            "level": "⭐",
            "duration": "10 min",
            "goal": "Energise the body and loosen stiff joints to start the day",
            "color": "#f5a623",
            "poses": [
                ("mountain",  None,      "Stand tall, breathe deeply — 5 full breaths"),
                ("chair",     None,      "Hold 30 s — wake up the legs"),
                ("warrior",   "Right",   "Hold 30 s, strong arms extended"),
                ("warrior",   "Left",    "Switch sides, hold 30 s"),
                ("triangle",  "Right",   "Side bend 20 s, reach high"),
                ("triangle",  "Left",    "Switch sides, 20 s"),
                ("downdog",   None,      "Hold 5 breaths — pedal the heels"),
                ("cobra",     None,      "3 slow reps, hold final one 20 s"),
                ("mountain",  None,      "Return to stillness — 3 deep breaths"),
            ],
        },
        {
            "name": "Balance & Focus",
            "emoji": "🎯",
            "level": "⭐⭐",
            "duration": "15 min",
            "goal": "Improve balance, concentration and inner calm",
            "color": "#e94560",
            "poses": [
                ("mountain",  None,      "Ground yourself — feel all 4 corners of feet"),
                ("tree",      "Right",   "45 s — find your drishti (gaze point)"),
                ("tree",      "Left",    "45 s — breathe steadily"),
                ("warrior",   "Right",   "45 s with strong, focused gaze"),
                ("warrior",   "Left",    "45 s — keep arms level"),
                ("triangle",  "Right",   "30 s — both legs straight and strong"),
                ("triangle",  "Left",    "30 s — reach your top arm high"),
                ("downdog",   None,      "Rest the mind — 5 slow breaths"),
                ("mountain",  None,      "Close eyes, notice stillness — 1 minute"),
            ],
        },
        {
            "name": "Core Strength",
            "emoji": "💪",
            "level": "⭐⭐⭐",
            "duration": "20 min",
            "goal": "Build core, arm and leg strength",
            "color": "#bd10e0",
            "poses": [
                ("mountain",  None,      "Activate posture muscles — feel tall & grounded"),
                ("chair",     None,      "Hold 30 s — set 1 of 3"),
                ("chair",     None,      "Hold 30 s — set 2 of 3, 10 s rest between"),
                ("plank",     None,      "20–40 s — keep hips perfectly level"),
                ("warrior",   "Right",   "45 s — strong extended arms"),
                ("warrior",   "Left",    "45 s — maintain power"),
                ("chair",     None,      "Final hold — push to your limit!"),
                ("downdog",   None,      "Recovery — 5 slow breaths"),
                ("cobra",     None,      "2 × 20 s — strengthen the spine"),
            ],
        },
        {
            "name": "Full-Body Stretch",
            "emoji": "🤸",
            "level": "⭐",
            "duration": "15 min",
            "goal": "Release tension and improve full-body flexibility",
            "color": "#7ed321",
            "poses": [
                ("mountain",            None,   "Body scan — notice areas of tension"),
                ("cobra",               None,   "Gentle backbend — 30 s, breathe into chest"),
                ("downdog",             None,   "Full body stretch — 5 breaths"),
                ("triangle",            "Right","Hip & hamstring opener — 30 s"),
                ("triangle",            "Left", "Switch sides — 30 s"),
                ("seated_forward_bend", None,   "Fold forward — hold 60 s, breathe deeply"),
                ("cobra",               None,   "Counter-stretch backbend — 20 s"),
                ("seated_forward_bend", None,   "Final deep hold — 90–120 s, surrender"),
            ],
        },
        {
            "name": "Evening Wind-Down",
            "emoji": "🌙",
            "level": "⭐",
            "duration": "10 min",
            "goal": "Calm the nervous system and prepare for restful sleep",
            "color": "#4a90e2",
            "poses": [
                ("mountain",            None,   "Slow breath — inhale 4 s, exhale 6 s"),
                ("triangle",            "Right","Gentle side stretch — 20 s"),
                ("triangle",            "Left", "Switch sides — 20 s"),
                ("downdog",             None,   "Decompress the spine — 5 breaths"),
                ("cobra",               None,   "Gentle backbend — 2 × 15 s"),
                ("seated_forward_bend", None,   "Long hold — 2 min, let go completely"),
                ("mountain",            None,   "Stand, eyes closed — gratitude moment"),
            ],
        },
        {
            "name": "Beginner's Journey",
            "emoji": "🌱",
            "level": "⭐",
            "duration": "12 min",
            "goal": "Learn all 9 fundamental poses safely and mindfully",
            "color": "#50e3c2",
            "poses": [
                ("mountain",            None,   "Start here — learn to stand tall"),
                ("cobra",               None,   "Floor warm-up — 2 × 15 s, very gentle"),
                ("downdog",             None,   "First inversion — hold 3 breaths"),
                ("warrior",             "Right","Power pose — 20 s"),
                ("warrior",             "Left", "Switch sides — 20 s"),
                ("triangle",            "Right","Side stretch — 15 s"),
                ("triangle",            "Left", "Switch sides — 15 s"),
                ("tree",                "Right","Balance — 20 s each leg"),
                ("seated_forward_bend", None,   "Cool-down stretch — 1 minute"),
            ],
        },
    ]

    flow_cols = st.columns(2, gap="large")
    for fi, flow in enumerate(FLOWS):
        with flow_cols[fi % 2]:
            with st.expander(
                f"{flow['emoji']}  {flow['name']}  ·  {flow['level']}  ·  {flow['duration']}",
                expanded=(fi == 0),
            ):
                st.markdown(
                    f'<p style="color:#aaa;margin:0 0 14px;font-size:0.9rem;">{flow["goal"]}</p>',
                    unsafe_allow_html=True,
                )
                for step_num, (pose_key, side, instruction) in enumerate(flow["poses"], 1):
                    pi = POSE_INFO.get(pose_key, {"emoji": "?", "color": "#888"})
                    side_badge = (
                        f'<span style="font-size:0.68rem;font-weight:700;padding:1px 6px;'
                        f'background:{pi["color"]}22;border:1px solid {pi["color"]}55;'
                        f'border-radius:20px;color:{pi["color"]};margin-left:6px;">'
                        f'{side}</span>' if side else ""
                    )
                    st.markdown(
                        f"""
                        <div style="display:flex;gap:12px;align-items:flex-start;
                                    margin-bottom:8px;padding:8px 12px;
                                    background:rgba(255,255,255,0.03);
                                    border-radius:10px;
                                    border-left:3px solid {pi['color']};">
                          <div style="min-width:26px;height:26px;border-radius:50%;
                                      background:{pi['color']}22;border:1px solid {pi['color']};
                                      display:flex;align-items:center;justify-content:center;
                                      font-size:0.72rem;font-weight:700;color:{pi['color']};">
                            {step_num}
                          </div>
                          <div style="flex:1;min-width:0;">
                            <div style="font-weight:600;color:white;font-size:0.88rem;">
                              {pi['emoji']}&nbsp; {pose_key.replace('_',' ').title()}{side_badge}
                            </div>
                            <div style="color:#aaa;font-size:0.78rem;margin-top:2px;">
                              {instruction}
                            </div>
                          </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )


# ═══════════════════════════════════════════════════════════════
# TAB 5 — ANALYTICS
# ═══════════════════════════════════════════════════════════════
with tab5:
    st.markdown("#### 📊 Session Analytics & Model Insights")

    # ── Session summary metrics
    history = st.session_state.history
    total   = st.session_state.total_scans

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Scans", total)
    m2.metric("Poses Found", len([h for h in history if h]))

    if history:
        avg_conf = np.mean([h["conf"] for h in history])
        m3.metric("Avg Confidence", f"{avg_conf*100:.1f}%")
        avg_score = np.mean([h.get("score", 0) for h in history])
        m4.metric("Avg Form Score", f"{avg_score:.0f}/100")
        most_common = max(
            set(h["pose"] for h in history),
            key=lambda p: sum(1 for h in history if h["pose"] == p),
        )
        pi = POSE_INFO.get(most_common, {"emoji": "?"})
        m5.metric("Favourite Pose", f"{pi['emoji']} {most_common.capitalize()}")
    else:
        m3.metric("Avg Confidence", "—")
        m4.metric("Avg Form Score", "—")
        m5.metric("Favourite Pose", "—")

    st.markdown("---")

    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        # ── Session history log
        st.markdown("##### 🕐 Prediction History")
        if not history:
            st.markdown(
                '<div class="tips-card" style="text-align:center;padding:2rem;">'
                '<span style="font-size:2rem">🔍</span><br>'
                '<span style="color:#888">No predictions yet.<br>'
                'Upload an image or use the webcam to get started.</span>'
                '</div>',
                unsafe_allow_html=True,
            )
        else:
            for h in reversed(history[-15:]):
                pi = POSE_INFO.get(h["pose"], {"emoji": "?", "color": "#888"})
                src_icon = "📷" if h["source"] == "upload" else "📸"
                sc = h.get("score", 0)
                sc_color = "#7ed321" if sc >= 80 else ("#f5a623" if sc >= 60 else "#e94560")
                st.markdown(
                    f"""
                    <div class="history-row">
                      <span style="font-size:1.4rem">{pi['emoji']}</span>
                      <div style="flex:1">
                        <b style="color:{pi['color']}">{h['pose'].replace('_',' ').title()}</b>
                        <span style="color:#666;font-size:0.8rem;margin-left:8px">{src_icon}</span>
                      </div>
                      <div style="text-align:right">
                        <div style="color:white;font-weight:700">{h['conf']*100:.1f}%</div>
                        <div style="color:{sc_color};font-size:0.72rem">⚫ {sc:.0f}/100</div>
                        <div style="color:#555;font-size:0.72rem">{h['ts']}</div>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            if st.button("🗑️ Clear History", key="clear_hist"):
                st.session_state.history = []
                st.session_state.total_scans = 0
                st.rerun()

    with col_right:
        # ── Pose frequency chart (session)
        st.markdown("##### 🥧 Pose Distribution (This Session)")
        if history:
            import collections
            counts = collections.Counter(h["pose"] for h in history)
            all_poses = list(POSE_INFO.keys())
            bars_html = ""
            max_count = max(counts.values()) if counts else 1
            for pose in all_poses:
                cnt = counts.get(pose, 0)
                pi  = POSE_INFO[pose]
                pct = cnt / max_count
                bars_html += (
                    f'<div style="display:flex;align-items:center;gap:10px;margin-bottom:10px;">'
                    f'<span style="width:70px;font-size:0.85rem;color:#ccc">{pi["emoji"]} {pose}</span>'
                    f'<div style="flex:1;background:#1e1e3a;border-radius:6px;height:16px;overflow:hidden;">'
                    f'<div style="width:{pct*100:.0f}%;background:{pi["color"]};height:100%;border-radius:6px;"></div>'
                    f'</div>'
                    f'<span style="width:28px;text-align:right;color:#aaa;font-size:0.85rem;">{cnt}</span>'
                    f'</div>'
                )
            st.markdown(f'<div style="margin-top:0.5rem">{bars_html}</div>', unsafe_allow_html=True)
        else:
            st.markdown(
                '<div class="tips-card" style="text-align:center;padding:2rem;">'
                '<span style="color:#888">Pose counts will appear here after predictions.</span>'
                '</div>',
                unsafe_allow_html=True,
            )

    st.markdown("---")

    # ── Model training plots
    st.markdown("##### 🧠 Model Training Insights")
    plot_col1, plot_col2 = st.columns([1, 1], gap="large")
    with plot_col1:
        if HIST_PNG.exists():
            st.image(str(HIST_PNG), caption="Training History — Accuracy & Loss", width='stretch')
        else:
            st.info("Training history plot not found. Run `python run_pipeline.py` first.")
    with plot_col2:
        if CM_PNG.exists():
            st.image(str(CM_PNG), caption="Confusion Matrix — Test Set", width='stretch')
        else:
            st.info("Confusion matrix not found. Run `python run_pipeline.py` first.")

    st.markdown("---")

    # ── Data Analysis charts (generated by data_analysis.py)
    ANALYSIS_PLOTS = [
        (DATA_DIR / "analysis_pca_2d.png",             "PCA 2-D Projection"),
        (DATA_DIR / "analysis_tsne_2d.png",            "t-SNE 2-D Projection"),
        (DATA_DIR / "analysis_landmark_heatmap.png",   "Mean Landmark Positions per Class"),
        (DATA_DIR / "analysis_feature_importance.png", "Top 20 Most Discriminative Features"),
    ]
    existing_analysis = [(p, cap) for p, cap in ANALYSIS_PLOTS if p.exists()]

    if existing_analysis:
        st.markdown("##### 🔬 Data Analysis Plots")
        st.markdown(
            '<p style="color:#888;font-size:0.85rem;margin-bottom:1rem;">'
            'Generated by <code>python data_analysis.py</code>. '
            'Re-run anytime after retraining to refresh.</p>',
            unsafe_allow_html=True,
        )
        for row_start in range(0, len(existing_analysis), 2):
            a_cols = st.columns(min(2, len(existing_analysis) - row_start), gap="large")
            for ci, (p, cap) in enumerate(existing_analysis[row_start : row_start + 2]):
                with a_cols[ci]:
                    st.image(str(p), caption=cap, width='stretch')

    st.markdown("---")

    # ── Model architecture summary
    st.markdown("##### 🏗️ Model Architecture")
    st.markdown(
        """
        <div class="tips-card">
        <table style="width:100%;border-collapse:collapse;font-size:0.9rem;color:#ccc;">
          <thead>
            <tr style="border-bottom:1px solid rgba(255,255,255,0.1);">
              <th style="text-align:left;padding:8px 12px;color:#96d5e9;">Layer</th>
              <th style="text-align:left;padding:8px 12px;color:#96d5e9;">Type</th>
              <th style="text-align:left;padding:8px 12px;color:#96d5e9;">Details</th>
            </tr>
          </thead>
          <tbody>
            <tr style="border-bottom:1px solid rgba(255,255,255,0.05);">
              <td style="padding:8px 12px;">Input</td>
              <td style="padding:8px 12px;color:#e94560;">—</td>
              <td style="padding:8px 12px;">132-D landmark vector (33 × 4)</td>
            </tr>
            <tr style="border-bottom:1px solid rgba(255,255,255,0.05);">
              <td style="padding:8px 12px;">Dense 1</td>
              <td style="padding:8px 12px;color:#f5a623;">ReLU</td>
              <td style="padding:8px 12px;">256 units + BatchNorm + Dropout(0.3)</td>
            </tr>
            <tr style="border-bottom:1px solid rgba(255,255,255,0.05);">
              <td style="padding:8px 12px;">Dense 2</td>
              <td style="padding:8px 12px;color:#f5a623;">ReLU</td>
              <td style="padding:8px 12px;">128 units + BatchNorm + Dropout(0.3)</td>
            </tr>
            <tr style="border-bottom:1px solid rgba(255,255,255,0.05);">
              <td style="padding:8px 12px;">Dense 3</td>
              <td style="padding:8px 12px;color:#7ed321;">ReLU</td>
              <td style="padding:8px 12px;">64 units + Dropout(0.2)</td>
            </tr>
            <tr>
              <td style="padding:8px 12px;">Output</td>
              <td style="padding:8px 12px;color:#50e3c2;">Softmax</td>
              <td style="padding:8px 12px;">9 classes · Sparse CE loss · Adam · L2 reg</td>
            </tr>
          </tbody>
        </table>
        </div>
        """,
        unsafe_allow_html=True,
    )
