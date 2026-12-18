# 🧘 Yoga Pose AI

A real-time yoga pose classification system using **MediaPipe Pose Landmarker** + a **TensorFlow MLP classifier**. Detects and classifies **9 yoga poses** from a webcam feed or static images, with coaching tips, pose-hold timer, and session analytics.

---

## Poses Supported (9 Classes)

| Pose | Emoji | Difficulty | Description |
|---|---|---|---|
| **Tree** | 🌳 | ⭐⭐ | Standing balance — one foot on inner thigh, arms raised |
| **Warrior II** | ⚔️ | ⭐⭐ | Wide stance, arms extended horizontally |
| **Downdog** | 🐕 | ⭐ | Inverted V — hips high, hands and feet on ground |
| **Cobra** | 🐍 | ⭐ | Prone — upper body raised by arms, legs flat |
| **Chair** | 🪑 | ⭐⭐⭐ | Deep knee bend, arms raised overhead |
| **Triangle** | 🔺 | ⭐⭐ | Wide stance, torso tilted sideways, one arm down / one up |
| **Mountain** | 🏔️ | ⭐ | Standing tall, feet together, arms at sides |
| **Plank** | 🪵 | ⭐⭐ | Body in a straight horizontal line on hands & toes |
| **Seated Forward Bend** | 🙇 | ⭐⭐ | Seated, legs straight, torso folded forward |

---

## Project Structure

```
yogaa/
├── run_pipeline.py                  # One-command full pipeline runner
├── app.py                           # Streamlit web demo (4 tabs)
├── requirements.txt
├── data/
│   ├── raw/                         # Synthetic stick-figure images (optional)
│   ├── yoga_landmarks.csv           # 3,600 landmark feature rows (9 × 400)
│   ├── yoga_model.h5                # Trained Keras MLP (9-class)
│   ├── label_encoder.npy            # Class name array
│   ├── pose_landmarker.task         # MediaPipe Tasks model
│   ├── training_history.png         # Accuracy/loss curves
│   └── confusion_matrix.png        # 9×9 confusion matrix
└── src/
    ├── generate_landmark_data.py    # Direct landmark CSV generator (9 poses)
    ├── generate_synthetic_data.py   # Stick-figure image generator (9 poses)
    ├── preprocess.py                # Image augmentation helpers
    ├── extract_landmarks.py         # Real-image → MediaPipe → CSV
    ├── train_model.py               # MLP training + evaluation
    ├── predict.py                   # Webcam / image inference + premium HUD
    └── download_dataset.py          # Kaggle dataset downloader
```

---

## Quick Start

### 1. Set up environment

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the full pipeline (generate data + train)

```powershell
python run_pipeline.py
```

Or step by step:

```powershell
python src/generate_landmark_data.py   # generate 3,600 landmark samples (9 poses)
python src/train_model.py              # train + evaluate + save plots
```

### 3. Streamlit web app

```powershell
streamlit run app.py
```

**App features:**
- 📷 **Upload Image** — classify pose from any photo + skeleton overlay + coaching tips
- 📸 **Webcam Capture** — single-shot webcam prediction
- 📚 **Pose Guide** — reference gallery with tips, benefits & difficulty for all 9 poses
- 📊 **Analytics** — session history, pose distribution chart, training plots & model info

### 4. Real-time webcam prediction

```powershell
# Live webcam with HUD
python src/predict.py

# Single image
python src/predict.py --image path/to/yoga_photo.jpg

# With skeleton overlay
python src/predict.py --debug

# Use a different camera
python src/predict.py --cam 1
```

**Webcam controls:** `q` — quit · `s` — screenshot · `r` — reset hold timer · `d` — toggle skeleton

---

## Pipeline Architecture

```
[generate_landmark_data.py]          [extract_landmarks.py]
   Synthetic 132-D landmarks   OR     Real photos → MediaPipe → CSV
   (9 poses, 400 each)                (requires data/raw/ populated)
              │                                    │
              └──────────────┬─────────────────────┘
                             │
                   data/yoga_landmarks.csv
                             │
                   [train_model.py]   →   yoga_model.h5
                             │
              ┌──────────────┴──────────────┐
              │                             │
          [predict.py]                  [app.py]
       webcam + HUD overlay         Streamlit web demo
```

---

## Model Architecture (MLP)

```
Input (132-D)  →  Dense(256, ReLU) → BatchNorm → Dropout(0.3)
               →  Dense(128, ReLU) → BatchNorm → Dropout(0.3)
               →  Dense(64,  ReLU) → Dropout(0.2)
               →  Dense(9, Softmax)
```

- **Optimizer:** Adam (lr=1e-3 with ReduceLROnPlateau)
- **Loss:** Sparse Categorical Cross-Entropy
- **Training data:** 3,600 synthetic samples (400 per class × 9 poses)
- **Augmentation:** horizontal flip, random scale ±15%, random translation ±5%, noise jitter

---

## Why Direct Landmark Generation?

MediaPipe's pose detector is trained on **real photographs** — stick figures produce only ~27% detection rate. By generating 132-D landmark vectors directly (`generate_landmark_data.py`), we get:

- ✅ 100% yield (no failed detections)
- ✅ Perfectly balanced classes
- ✅ Controllable noise, scale, flip, and translation augmentation
- ✅ 3,600 samples in seconds vs. hours of photo collection

The real-image pipeline (`extract_landmarks.py`) remains available for training on actual photos.

---

## Using a Real Dataset

To upgrade from synthetic to real yoga images (Kaggle):

```powershell
python src/download_dataset.py      # follow Kaggle API setup instructions
python src/extract_landmarks.py     # extract MediaPipe landmarks
python src/train_model.py           # retrain on real-world data
```

---

## Requirements

```
opencv-python
mediapipe
numpy
pandas
scikit-learn
tensorflow
matplotlib
seaborn
streamlit
pillow
jupyter
kaggle
```
