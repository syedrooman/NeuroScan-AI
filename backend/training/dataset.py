"""Dataset inspection, leak/duplicate detection, and consistent preprocessing loaders.

Usage (from backend/):
    python -m training.dataset
"""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split

from app.config import (
    CLASS_FOLDER_MAP,
    CLASS_NAMES,
    DATASET_DIR,
    DATASET_SUMMARY_PATH,
    FOLDER_NAMES,
    INPUT_HEIGHT,
    INPUT_WIDTH,
    OUTPUTS_DIR,
    REPORTS_DIR,
    TEST_DIR,
    TRAIN_DIR,
)
from app.services.preprocessing import preprocess_rgb_array

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_split_folders(split_dir: Path) -> Dict[str, Path]:
    """Map canonical display labels to actual class subfolders (case-insensitive)."""
    mapping: Dict[str, Path] = {}
    if not split_dir.exists():
        return mapping
    for child in sorted(split_dir.iterdir()):
        if not child.is_dir():
            continue
        key = child.name.strip().lower().replace("_", "").replace(" ", "")
        if key == "glioma":
            mapping["Glioma"] = child
        elif key == "meningioma":
            mapping["Meningioma"] = child
        elif key == "pituitary":
            mapping["Pituitary"] = child
        elif key in ("notumor", "no"):
            mapping["No Tumor"] = child
    return mapping


def inspect_dataset(dataset_dir: Path = DATASET_DIR) -> Dict:
    """Perform a full audit of Training and Testing splits without altering images."""
    train_dir = dataset_dir / "Training"
    test_dir = dataset_dir / "Testing"

    train_folders = _resolve_split_folders(train_dir)
    test_folders = _resolve_split_folders(test_dir)

    if not train_folders or not test_folders:
        summary = {
            "present": False,
            "total_images": 0,
            "training_counts": {},
            "testing_counts": {},
            "formats": {},
            "corrupted_count": 0,
            "corrupted_files": [],
            "duplicate_count": 0,
            "train_test_overlap_count": 0,
            "dimension_stats": {},
            "class_imbalance_ratio": 0.0,
            "notes": (
                "Kaggle Brain Tumor MRI dataset was not found. Extract the dataset so that "
                "Training/ and Testing/ each contain glioma, meningioma, pituitary, and notumor "
                f"subfolders under: {dataset_dir}"
            ),
        }
        _save_summary_and_report(summary)
        return summary

    training_counts: Dict[str, int] = {}
    testing_counts: Dict[str, int] = {}
    formats = Counter()
    widths: List[int] = []
    heights: List[int] = []
    corrupted_files: List[str] = []

    train_hashes: Dict[str, List[str]] = defaultdict(list)
    test_hashes: Dict[str, List[str]] = defaultdict(list)

    def scan_split(folders: Dict[str, Path], target_counts: Dict[str, int], hash_map):
        for cls_name in CLASS_NAMES:
            folder = folders.get(cls_name)
            if folder is None:
                target_counts[cls_name] = 0
                continue
            files = [
                p for p in sorted(folder.rglob("*"))
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            ]
            valid_count = 0
            for fp in files:
                try:
                    with Image.open(fp) as img:
                        fmt = (img.format or fp.suffix.lstrip(".")).upper()
                        w, h = img.size
                        img.verify()
                    formats[fmt] += 1
                    widths.append(w)
                    heights.append(h)
                    digest = _md5_file(fp)
                    hash_map[digest].append(str(fp.relative_to(dataset_dir)))
                    valid_count += 1
                except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
                    corrupted_files.append(str(fp.relative_to(dataset_dir)))
            target_counts[cls_name] = valid_count

    scan_split(train_folders, training_counts, train_hashes)
    scan_split(test_folders, testing_counts, test_hashes)

    train_dups = sum(len(v) - 1 for v in train_hashes.values() if len(v) > 1)
    test_dups = sum(len(v) - 1 for v in test_hashes.values() if len(v) > 1)
    overlap_hashes = set(train_hashes.keys()) & set(test_hashes.keys())

    train_total = sum(training_counts.values())
    test_total = sum(testing_counts.values())
    nonzero_counts = [c for c in training_counts.values() if c > 0]
    imbalance_ratio = (
        round(max(nonzero_counts) / min(nonzero_counts), 2)
        if nonzero_counts
        else 0.0
    )

    summary = {
        "present": (train_total + test_total) > 0,
        "total_images": train_total + test_total,
        "training_total": train_total,
        "testing_total": test_total,
        "training_counts": training_counts,
        "testing_counts": testing_counts,
        "formats": dict(formats),
        "corrupted_count": len(corrupted_files),
        "corrupted_files": corrupted_files[:50],
        "duplicate_count": train_dups + test_dups,
        "train_duplicates": train_dups,
        "test_duplicates": test_dups,
        "train_test_overlap_count": len(overlap_hashes),
        "class_imbalance_ratio": imbalance_ratio,
        "dimension_stats": {
            "min_width": int(min(widths)) if widths else 0,
            "max_width": int(max(widths)) if widths else 0,
            "median_width": int(np.median(widths)) if widths else 0,
            "min_height": int(min(heights)) if heights else 0,
            "max_height": int(max(heights)) if heights else 0,
            "median_height": int(np.median(heights)) if heights else 0,
        },
        "notes": (
            f"Warning: {len(overlap_hashes)} exact hash overlaps detected between Training and Testing splits. "
            "Deduplicate or exclude overlapping hashes before final evaluation to prevent data leakage."
            if overlap_hashes
            else "No exact MD5 overlap detected between Training and Testing splits."
        ),
    }

    _save_summary_and_report(summary)
    return summary


def _save_summary_and_report(summary: Dict) -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    DATASET_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# NeuroScan AI — Dataset Inspection Report",
        "",
        f"- **Dataset Present:** `{summary['present']}`",
        f"- **Total Valid Images:** `{summary['total_images']}`",
        f"- **Corrupted / Unreadable Files:** `{summary['corrupted_count']}`",
        f"- **Within-Split Exact Duplicates:** `{summary['duplicate_count']}`",
        f"- **Train–Test Exact Hash Overlap:** `{summary['train_test_overlap_count']}`",
        f"- **Training Class Imbalance Ratio:** `{summary.get('class_imbalance_ratio', 0.0)}`",
        "",
    ]
    if summary["present"]:
        lines += [
            "## Class Distribution",
            "",
            "| Category | Training | Testing | Total |",
            "| :--- | :---: | :---: | :---: |",
        ]
        for cls in CLASS_NAMES:
            tr = summary["training_counts"].get(cls, 0)
            te = summary["testing_counts"].get(cls, 0)
            lines.append(f"| {cls} | {tr} | {te} | {tr + te} |")
        dims = summary.get("dimension_stats", {})
        lines += [
            "",
            "## Image Formats",
            f"`{summary['formats']}`",
            "",
            "## Dimension Summary",
            f"- Width: min={dims.get('min_width')}, median={dims.get('median_width')}, max={dims.get('max_width')}",
            f"- Height: min={dims.get('min_height')}, median={dims.get('median_height')}, max={dims.get('max_height')}",
            "",
        ]
    lines += [
        "## Audit Notes",
        summary.get("notes", ""),
        "",
    ]

    (REPORTS_DIR / "dataset_report.md").write_text("\n".join(lines), encoding="utf-8")


def collect_split_paths(
    split_dir: Path,
    exclude_hashes: set | None = None,
) -> Tuple[List[str], List[int]]:
    """Collect valid image paths and fixed integer labels (matching CLASS_NAMES)."""
    folders = _resolve_split_folders(split_dir)
    paths: List[str] = []
    labels: List[int] = []
    seen_hashes = set()

    for idx, cls_name in enumerate(CLASS_NAMES):
        folder = folders.get(cls_name)
        if not folder:
            continue
        for fp in sorted(folder.rglob("*")):
            if not (fp.is_file() and fp.suffix.lower() in {".jpg", ".jpeg", ".png"}):
                continue
            digest = _md5_file(fp)
            if exclude_hashes and digest in exclude_hashes:
                continue
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)
            paths.append(str(fp))
            labels.append(idx)
    return paths, labels


def build_train_val_test_splits(
    val_size: float = 0.2,
    random_state: int = 42,
):
    """Build leakage-free stratified train/val/test path lists."""
    test_paths, test_labels = collect_split_paths(TEST_DIR)
    test_hashes = {_md5_file(Path(p)) for p in test_paths}
    train_all_paths, train_all_labels = collect_split_paths(
        TRAIN_DIR, exclude_hashes=test_hashes
    )

    if not train_all_paths or not test_paths:
        raise FileNotFoundError(
            "Dataset splits are missing. Place Kaggle MRI folders in dataset/Training and dataset/Testing."
        )

    train_paths, val_paths, train_labels, val_labels = train_test_split(
        train_all_paths,
        train_all_labels,
        test_size=val_size,
        stratify=train_all_labels,
        random_state=random_state,
    )
    return (train_paths, train_labels), (val_paths, val_labels), (test_paths, test_labels)


def load_and_preprocess_path(path_str: str) -> np.ndarray:
    """Load an image from disk and run the exact inference preprocessing pipeline."""
    bgr = cv2.imread(path_str, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Failed to read image: {path_str}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    prep = preprocess_rgb_array(rgb, target_size=(INPUT_WIDTH, INPUT_HEIGHT), apply_clahe=True)
    return prep.model_input[0]  # (224, 224, 3) float32 in [0, 1]


def make_tf_dataset(
    paths: List[str],
    labels: List[int],
    batch_size: int = 32,
    shuffle: bool = False,
    augment: bool = False,
    seed: int = 42,
):
    """Create a tf.data.Dataset using canonical OpenCV preprocessing."""
    import tensorflow as tf

    num_classes = len(CLASS_NAMES)
    one_hot = tf.keras.utils.to_categorical(labels, num_classes=num_classes)

    def _py_load(path_bytes):
        img = load_and_preprocess_path(path_bytes.numpy().decode("utf-8"))
        return img

    def _tf_map(path_tensor, label_tensor):
        img = tf.py_function(func=_py_load, inp=[path_tensor], Tout=tf.float32)
        img.set_shape((INPUT_HEIGHT, INPUT_WIDTH, 3))
        return img, label_tensor

    ds = tf.data.Dataset.from_tensor_slices((paths, one_hot))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(paths), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(_tf_map, num_parallel_calls=tf.data.AUTOTUNE)

    if augment:
        aug_layer = tf.keras.Sequential(
            [
                tf.keras.layers.RandomFlip("horizontal"),
                tf.keras.layers.RandomRotation(0.06),
                tf.keras.layers.RandomTranslation(0.05, 0.05),
                tf.keras.layers.RandomZoom(0.08),
            ],
            name="train_only_augmentation",
        )
        ds = ds.batch(batch_size).map(
            lambda x, y: (aug_layer(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    else:
        ds = ds.batch(batch_size)

    return ds.prefetch(tf.data.AUTOTUNE)


if __name__ == "__main__":
    result = inspect_dataset()
    print(json.dumps(result, indent=2))
