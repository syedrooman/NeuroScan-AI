"""Evaluation pipeline on the untouched Testing split.

Usage (from backend/):
    python -m training.evaluate
"""

import json
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from app.config import (
    CLASS_NAMES,
    DEFAULT_MODEL_PATH,
    EVALUATION_METRICS_PATH,
    OUTPUTS_DIR,
    REPORTS_DIR,
    TEST_DIR,
    TRAINING_HISTORY_PATH,
)
from training.dataset import collect_split_paths
from training.train import build_fast_dataset, preload_preprocessed_uint8


def _plot_confusion_matrix(cm: np.ndarray, out_path):
    plt.figure(figsize=(6.5, 5.2), facecolor="#F7F7F4")
    ax = sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap=sns.light_palette("#71847A", as_cmap=True),
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        linewidths=0.8,
        linecolor="#E5E6E0",
        cbar=True,
    )
    ax.set_xlabel("Predicted Category", color="#343D39", fontsize=10, fontweight="bold")
    ax.set_ylabel("True Category", color="#343D39", fontsize=10, fontweight="bold")
    ax.set_title("NeuroScan AI — Test Set Confusion Matrix", color="#343D39", fontsize=12, pad=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, facecolor="#F7F7F4")
    plt.close()


def _plot_training_curves(history_points, out_path):
    if not history_points:
        return
    epochs = [p["epoch"] for p in history_points]
    acc = [p["accuracy"] * 100 for p in history_points]
    val_acc = [p["val_accuracy"] * 100 for p in history_points]
    loss = [p["loss"] for p in history_points]
    val_loss = [p["val_loss"] for p in history_points]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), facecolor="#F7F7F4")
    axes[0].plot(epochs, acc, color="#343D39", linewidth=2, label="Training")
    axes[0].plot(epochs, val_acc, color="#71847A", linewidth=2, linestyle="--", label="Validation")
    axes[0].set_title("Accuracy (%)", color="#343D39", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend()

    axes[1].plot(epochs, loss, color="#343D39", linewidth=2, label="Training")
    axes[1].plot(epochs, val_loss, color="#C4AD91", linewidth=2, linestyle="--", label="Validation")
    axes[1].set_title("Loss (Categorical Cross-Entropy)", color="#343D39", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=180, facecolor="#F7F7F4")
    plt.close()


def main():
    if not DEFAULT_MODEL_PATH.exists():
        raise SystemExit(
            f"No trained model found at {DEFAULT_MODEL_PATH}. Run `python -m training.train` first."
        )

    test_paths, test_labels = collect_split_paths(TEST_DIR)
    if not test_paths:
        raise SystemExit("No testing images found under dataset/Testing/.")

    print(f"Loading model from {DEFAULT_MODEL_PATH}...")
    model = tf.keras.models.load_model(str(DEFAULT_MODEL_PATH))

    test_imgs = preload_preprocessed_uint8(test_paths, "test")
    test_ds = build_fast_dataset(test_imgs, test_labels, batch_size=64, shuffle=False, augment=False)
    test_loss, test_acc = model.evaluate(test_ds, verbose=1)

    y_probs = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(y_probs, axis=1)
    y_true = np.array(test_labels)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
    report = classification_report(
        y_true, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )

    per_class = {
        cls: {
            "precision": round(float(report[cls]["precision"]), 4),
            "recall": round(float(report[cls]["recall"]), 4),
            "f1_score": round(float(report[cls]["f1-score"]), 4),
            "support": int(report[cls]["support"]),
        }
        for cls in CLASS_NAMES
    }

    history_points = []
    final_train_acc = None
    final_val_acc = None
    final_train_loss = None
    final_val_loss = None
    if TRAINING_HISTORY_PATH.exists():
        raw_hist = json.loads(TRAINING_HISTORY_PATH.read_text(encoding="utf-8"))
        history_points = raw_hist.get("history", [])
        if history_points:
            final_train_acc = history_points[-1]["accuracy"]
            final_val_acc = history_points[-1]["val_accuracy"]
            final_train_loss = history_points[-1]["loss"]
            final_val_loss = history_points[-1]["val_loss"]

    metrics = {
        "test_accuracy": round(float(test_acc), 4),
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "test_loss": round(float(test_loss), 4),
        "total_test_samples": int(len(y_true)),
        "confusion_matrix": cm.tolist(),
        "class_names": CLASS_NAMES,
        "per_class": per_class,
        "training_history": history_points,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "final_train_accuracy": final_train_acc,
        "final_val_accuracy": final_val_acc,
        "final_train_loss": final_train_loss,
        "final_val_loss": final_val_loss,
    }

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    EVALUATION_METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    _plot_confusion_matrix(cm, REPORTS_DIR / "confusion_matrix.png")
    _plot_training_curves(history_points, REPORTS_DIR / "training_curves.png")

    print("\n=== EVALUATION SUMMARY (UNTOUCHED TEST SET) ===")
    print(f"Test Accuracy:   {metrics['test_accuracy'] * 100:.2f}%")
    print(f"Macro Precision: {metrics['macro_precision'] * 100:.2f}%")
    print(f"Macro Recall:    {metrics['macro_recall'] * 100:.2f}%")
    print(f"Macro F1-Score:  {metrics['macro_f1'] * 100:.2f}%")
    print(f"Test Loss:       {metrics['test_loss']:.4f}")
    print(f"Saved JSON to:   {EVALUATION_METRICS_PATH}")
    print(f"Saved plots to:  {REPORTS_DIR}")


if __name__ == "__main__":
    main()
