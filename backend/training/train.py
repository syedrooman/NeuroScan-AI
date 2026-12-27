"""Fast RAM-cached training pipeline for the custom NeuroScan AI 4-block CNN.

Pre-computes the exact canonical OpenCV preprocessing (identical to inference)
once into compact uint8 arrays in RAM so CPU epochs run without disk/GIL bottlenecks.

Usage (from backend/):
    python -m training.train --epochs 20 --batch-size 64
"""

import argparse
import json
import time
from collections import Counter

import cv2
import numpy as np
import tensorflow as tf

from app.config import (
    CLASS_NAMES,
    DEFAULT_MODEL_PATH,
    INPUT_HEIGHT,
    INPUT_WIDTH,
    OUTPUTS_DIR,
    SAVED_MODELS_DIR,
    TRAINING_HISTORY_PATH,
)
from app.services.preprocessing import preprocess_rgb_array
from training.dataset import build_train_val_test_splits, inspect_dataset
from training.model import build_neuroscan_cnn


def preload_preprocessed_uint8(paths: list[str], label: str) -> np.ndarray:
    """Apply canonical OpenCV CLAHE preprocessing once and store as (N, 224, 224, 1) uint8."""
    t0 = time.time()
    n = len(paths)
    arr = np.empty((n, INPUT_HEIGHT, INPUT_WIDTH, 1), dtype=np.uint8)
    for i, p in enumerate(paths):
        bgr = cv2.imread(p, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Unreadable image during preload: {p}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        prep = preprocess_rgb_array(
            rgb, target_size=(INPUT_WIDTH, INPUT_HEIGHT), apply_clahe=True
        )
        arr[i, :, :, 0] = prep.enhanced_gray
    print(f"    Preloaded {n} {label} images in {time.time() - t0:.1f}s ({arr.nbytes / 1e6:.1f} MB)", flush=True)
    return arr


def build_fast_dataset(
    images_u8: np.ndarray,
    labels: list[int],
    batch_size: int = 64,
    shuffle: bool = False,
    augment: bool = False,
    seed: int = 42,
):
    one_hot = tf.keras.utils.to_categorical(labels, num_classes=len(CLASS_NAMES))
    ds = tf.data.Dataset.from_tensor_slices((images_u8, one_hot))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(labels), seed=seed, reshuffle_each_iteration=True)

    ds = ds.batch(batch_size)

    def _to_rgb_float(x, y):
        x = tf.cast(x, tf.float32) / 255.0
        x = tf.repeat(x, repeats=3, axis=-1)  # (B, 224, 224, 3) identical to cv2 GRAY2RGB
        return x, y

    ds = ds.map(_to_rgb_float, num_parallel_calls=tf.data.AUTOTUNE)

    if augment:
        aug_layer = tf.keras.Sequential(
            [
                tf.keras.layers.RandomFlip("horizontal"),
                tf.keras.layers.RandomRotation(0.05),
                tf.keras.layers.RandomTranslation(0.04, 0.04),
                tf.keras.layers.RandomZoom(0.06),
            ],
            name="train_only_augmentation",
        )
        ds = ds.map(
            lambda x, y: (aug_layer(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    return ds.prefetch(tf.data.AUTOTUNE)


def compute_balanced_weights(labels):
    counts = Counter(labels)
    total = sum(counts.values())
    n_classes = len(CLASS_NAMES)
    return {
        cls_idx: total / (n_classes * max(1, counts.get(cls_idx, 1)))
        for cls_idx in range(n_classes)
    }


def main():
    parser = argparse.ArgumentParser(description="Train NeuroScan AI custom CNN")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--val-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(args.seed)

    print("1/4 Inspecting dataset...", flush=True)
    summary = inspect_dataset()
    if not summary["present"]:
        raise SystemExit(summary["notes"])

    print("2/4 Building stratified leakage-free splits & preloading into RAM...", flush=True)
    (train_p, train_y), (val_p, val_y), (test_p, _) = build_train_val_test_splits(
        val_size=args.val_size, random_state=args.seed
    )
    print(f"    Train: {len(train_p)} | Val: {len(val_p)} | Untouched Test: {len(test_p)}", flush=True)

    train_imgs = preload_preprocessed_uint8(train_p, "train")
    val_imgs = preload_preprocessed_uint8(val_p, "val")

    train_ds = build_fast_dataset(
        train_imgs, train_y, batch_size=args.batch_size, shuffle=True, augment=True, seed=args.seed
    )
    val_ds = build_fast_dataset(
        val_imgs, val_y, batch_size=args.batch_size, shuffle=False, augment=False
    )

    class_weights = compute_balanced_weights(train_y)
    print(f"    Class weights: { {CLASS_NAMES[k]: round(v, 3) for k, v in class_weights.items()} }", flush=True)

    print("3/4 Building custom 4-block CNN...", flush=True)
    model = build_neuroscan_cnn(learning_rate=args.lr)
    print(f"    Total params: {model.count_params():,} | Grad-CAM map: {model.get_layer('conv4_conv').output.shape}", flush=True)

    SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(DEFAULT_MODEL_PATH),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-5,
            verbose=1,
        ),
    ]

    print("4/4 Training started...", flush=True)
    t_start = time.time()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=2,
    )
    print(f"    Training finished in {(time.time() - t_start) / 60:.2f} min", flush=True)

    history_payload = {
        "epochs_requested": args.epochs,
        "epochs_completed": len(history.history["loss"]),
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "training_minutes": round((time.time() - t_start) / 60.0, 2),
        "history": [
            {
                "epoch": i + 1,
                "accuracy": float(history.history["accuracy"][i]),
                "val_accuracy": float(history.history["val_accuracy"][i]),
                "loss": float(history.history["loss"][i]),
                "val_loss": float(history.history["val_loss"][i]),
            }
            for i in range(len(history.history["loss"]))
        ],
    }
    TRAINING_HISTORY_PATH.write_text(json.dumps(history_payload, indent=2), encoding="utf-8")
    print(f"Best model saved to: {DEFAULT_MODEL_PATH}", flush=True)
    print(f"Training history saved to: {TRAINING_HISTORY_PATH}", flush=True)


if __name__ == "__main__":
    main()
