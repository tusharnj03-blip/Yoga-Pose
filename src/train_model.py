"""
train_model.py
--------------
Trains an MLP classifier on the MediaPipe landmark CSV.
Saves:
  - data/yoga_model.h5          : trained Keras model
  - data/label_encoder.npy      : class name array (numpy)
  - data/training_history.png   : accuracy/loss curves
  - data/confusion_matrix.png   : N×N confusion matrix heat-map
  - data/eval_report.txt        : full classification report (text)
"""

import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
)

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, regularizers


# ── paths ──────────────────────────────────────────────────────────────────────
DATA_DIR    = Path("data")
CSV_PATH    = DATA_DIR / "yoga_landmarks.csv"
MODEL_PATH  = DATA_DIR / "yoga_model.h5"
LABEL_PATH  = DATA_DIR / "label_encoder.npy"
HIST_PNG    = DATA_DIR / "training_history.png"
CM_PNG      = DATA_DIR / "confusion_matrix.png"
REPORT_TXT  = DATA_DIR / "eval_report.txt"


# ── helpers ────────────────────────────────────────────────────────────────────
def load_data(csv_path: Path):
    print(f"Loading dataset: {csv_path}")
    df = pd.read_csv(csv_path)
    X  = df.drop(columns=["filename", "label"]).values.astype(np.float32)
    y_raw = df["label"].values
    le = LabelEncoder()
    y  = le.fit_transform(y_raw)
    print(f"Classes ({len(le.classes_)}): {list(le.classes_)}")
    print(f"Original samples: {len(X)}")

    # Oversample minority classes to ensure train_test_split does not fail
    unique_classes, counts = np.unique(y, return_counts=True)
    X_resampled = [X]
    y_resampled = [y]
    min_samples = 10

    for cls, count in zip(unique_classes, counts):
        if count < min_samples:
            needed = min_samples - count
            idx = np.where(y == cls)[0]
            rng = np.random.default_rng(42)
            dup_idx = rng.choice(idx, size=needed, replace=True)
            X_resampled.append(X[dup_idx])
            y_resampled.append(y[dup_idx])
            class_name = le.inverse_transform([cls])[0]
            print(f"  Oversampling class '{class_name}': duplicated {needed} times to reach {min_samples} samples")

    if len(X_resampled) > 1:
        X = np.concatenate(X_resampled, axis=0)
        y = np.concatenate(y_resampled, axis=0)
        print(f"Total resampled samples: {len(X)}")

    return X, y, le


def build_model(input_dim: int, num_classes: int) -> tf.keras.Model:
    """
    MLP with two wide hidden layers + batch-norm + dropout.
    L2 regularisation added to help generalise on real-world data.
    """
    model = models.Sequential([
        layers.Input(shape=(input_dim,)),

        layers.Dense(256, activation="relu",
                     kernel_regularizer=regularizers.l2(1e-4)),
        layers.BatchNormalization(),
        layers.Dropout(0.3),

        layers.Dense(128, activation="relu",
                     kernel_regularizer=regularizers.l2(1e-4)),
        layers.BatchNormalization(),
        layers.Dropout(0.3),

        layers.Dense(64, activation="relu",
                     kernel_regularizer=regularizers.l2(1e-4)),
        layers.Dropout(0.2),

        layers.Dense(num_classes, activation="softmax"),
    ], name="yoga_mlp")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_history(history, save_path: Path):
    dark_bg   = "#1a1a2e"
    panel_bg  = "#16213e"
    spine_col = "#0f3460"

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    fig.patch.set_facecolor(dark_bg)

    for ax in axes:
        ax.set_facecolor(panel_bg)
        for spine in ax.spines.values():
            spine.set_edgecolor(spine_col)
        ax.tick_params(colors="white")
        ax.xaxis.label.set_color("white")
        ax.yaxis.label.set_color("white")
        ax.title.set_color("white")
        ax.grid(True, color=spine_col, linewidth=0.5, linestyle="--", alpha=0.5)

    # ── Accuracy
    axes[0].plot(history.history["accuracy"],     color="#e94560", lw=2, label="Train")
    axes[0].plot(history.history["val_accuracy"], color="#60d5ea", lw=2, linestyle="--", label="Val")
    axes[0].set_title("Accuracy", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend(facecolor=dark_bg, labelcolor="white", framealpha=0.8)
    axes[0].yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1))

    # ── Loss
    axes[1].plot(history.history["loss"],     color="#e94560", lw=2, label="Train")
    axes[1].plot(history.history["val_loss"], color="#60d5ea", lw=2, linestyle="--", label="Val")
    axes[1].set_title("Loss", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend(facecolor=dark_bg, labelcolor="white", framealpha=0.8)

    total_epochs = len(history.history["accuracy"])
    plt.suptitle(
        f"Training History  ({total_epochs} epochs)",
        color="white", fontsize=15, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"Training history → {save_path}")


def plot_confusion_matrix(y_true, y_pred, class_names, save_path: Path):
    cm  = confusion_matrix(y_true, y_pred)
    n   = len(class_names)
    fig_h = max(5, n * 0.7)
    fig_w = max(6, n * 0.9)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#16213e")

    sns.heatmap(
        cm, annot=True, fmt="d",
        xticklabels=class_names, yticklabels=class_names,
        cmap="YlOrRd", ax=ax,
        linewidths=0.5, linecolor="#0f3460",
        annot_kws={"color": "white", "fontsize": 10},
    )
    ax.set_xlabel("Predicted", color="white", fontsize=11)
    ax.set_ylabel("Actual",    color="white", fontsize=11)
    ax.set_title("Confusion Matrix", color="white", fontsize=13, fontweight="bold")
    ax.tick_params(colors="white", labelsize=9)
    plt.xticks(rotation=30, ha="right")

    cbar = ax.collections[0].colorbar
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(plt.getp(cbar.ax, "yticklabels"), color="white")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"Confusion matrix → {save_path}")


def print_banner(text: str, width: int = 62):
    print(f"\n{'─' * width}")
    print(f"  {text}")
    print(f"{'─' * width}")


def save_eval_report(
    y_true, y_pred, class_names,
    test_loss: float, test_acc: float,
    num_epochs: int, save_path: Path,
):
    report = classification_report(y_true, y_pred, target_names=class_names)
    lines  = [
        "Yoga Pose AI — Evaluation Report",
        "=" * 50,
        f"Test Loss     : {test_loss:.6f}",
        f"Test Accuracy : {test_acc * 100:.2f}%",
        f"Epochs trained: {num_epochs}",
        f"Classes       : {len(class_names)}",
        "=" * 50,
        "",
        "Classification Report:",
        report,
    ]
    text = "\n".join(lines)
    save_path.write_text(text, encoding="utf-8")
    print(f"Evaluation report → {save_path}")
    return text


# ── main ───────────────────────────────────────────────────────────────────────
def main():
    if not CSV_PATH.exists():
        print(f"[ERROR] Dataset not found at '{CSV_PATH}'.")
        print("        Run src/generate_landmark_data.py first.")
        sys.exit(1)

    DATA_DIR.mkdir(exist_ok=True)

    # ── Load & split
    X, y, le = load_data(CSV_PATH)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.15, random_state=42, stratify=y_train
    )
    print(f"Split  →  Train: {len(X_train)}  |  Val: {len(X_val)}  |  Test: {len(X_test)}")

    # ── Build
    model = build_model(input_dim=X.shape[1], num_classes=len(le.classes_))
    model.summary()

    # ── Callbacks
    cb_list = [
        callbacks.EarlyStopping(
            monitor="val_loss", patience=15, restore_best_weights=True, verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=7, verbose=1,
        ),
        callbacks.ModelCheckpoint(
            str(MODEL_PATH), save_best_only=True, verbose=1,
        ),
    ]

    # ── Train
    print_banner("Training MLP…")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=150,
        batch_size=32,
        callbacks=cb_list,
        verbose=1,
    )
    num_epochs = len(history.history["accuracy"])

    # ── Evaluate
    print_banner("Test-set Evaluation")
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"  Loss     : {test_loss:.6f}")
    print(f"  Accuracy : {test_acc * 100:.2f}%")

    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    # ── Per-class accuracy table
    print_banner("Per-class Accuracy")
    cm = confusion_matrix(y_test, y_pred)
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    header = f"  {'Pose':<25} {'Correct':>8} {'Total':>8} {'Accuracy':>10}"
    print(header)
    print(f"  {'─'*25} {'─'*8} {'─'*8} {'─'*10}")
    for i, cls in enumerate(le.classes_):
        total   = int(cm.sum(axis=1)[i])
        correct = int(cm.diagonal()[i])
        acc_pct = per_class_acc[i] * 100
        print(f"  {cls:<25} {correct:>8} {total:>8} {acc_pct:>9.1f}%")

    # ── Save artifacts
    np.save(str(LABEL_PATH), le.classes_)
    print(f"\nLabel encoder → {LABEL_PATH}")

    save_eval_report(y_test, y_pred, le.classes_, test_loss, test_acc, num_epochs, REPORT_TXT)
    plot_history(history, HIST_PNG)
    plot_confusion_matrix(y_test, y_pred, le.classes_, CM_PNG)

    print_banner(f"Training complete  |  {num_epochs} epochs  |  Acc {test_acc*100:.1f}%")
    print(f"  Model  : {MODEL_PATH}")
    print(f"  Labels : {LABEL_PATH}")
    print(f"  Report : {REPORT_TXT}\n")


if __name__ == "__main__":
    main()
