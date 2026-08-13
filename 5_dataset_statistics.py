"""
5_dataset_statistics.py  (NEW)

Computes and visualizes:
  - class distribution per split
  - bounding box size distribution (relative to image area)
  - image resolution distribution
  - boxes-per-image distribution

Saves charts to reports/stats/ and a summary json.

Usage:
    python 5_dataset_statistics.py
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from tqdm import tqdm

from config import MERGED_DIR, CLASS_NAMES, SPLITS, REPORTS_DIR

STATS_DIR = os.path.join(REPORTS_DIR, "stats")


def analyze_split(split):
    img_dir = os.path.join(MERGED_DIR, split, "images")
    lbl_dir = os.path.join(MERGED_DIR, split, "labels")

    class_counts = {c: 0 for c in CLASS_NAMES}
    box_areas = []
    boxes_per_image = []
    resolutions = []

    label_files = glob.glob(os.path.join(lbl_dir, "*.txt"))
    for lbl_path in tqdm(label_files, desc=f"stats:{split}"):
        base = os.path.splitext(os.path.basename(lbl_path))[0]
        img_matches = [p for ext in (".jpg", ".jpeg", ".png", ".bmp", ".webp")
                       for p in [os.path.join(img_dir, base + ext)] if os.path.isfile(p)]
        if img_matches:
            try:
                with Image.open(img_matches[0]) as im:
                    resolutions.append(im.size)
            except Exception:
                pass

        with open(lbl_path, "r") as f:
            lines = [l.strip() for l in f if l.strip()]
        boxes_per_image.append(len(lines))
        for line in lines:
            parts = line.split()
            cls_id = int(parts[0])
            w, h = float(parts[3]), float(parts[4])
            if 0 <= cls_id < len(CLASS_NAMES):
                class_counts[CLASS_NAMES[cls_id]] += 1
            box_areas.append(w * h)

    return {
        "class_counts": class_counts,
        "box_areas": box_areas,
        "boxes_per_image": boxes_per_image,
        "resolutions": resolutions,
        "num_images": len(label_files),
    }


def main():
    os.makedirs(STATS_DIR, exist_ok=True)
    all_stats = {split: analyze_split(split) for split in SPLITS}

    # --- class distribution plot ---
    fig, ax = plt.subplots(figsize=(8, 5))
    width = 0.25
    x = range(len(CLASS_NAMES))
    for i, split in enumerate(SPLITS):
        counts = [all_stats[split]["class_counts"][c] for c in CLASS_NAMES]
        ax.bar([xi + i * width for xi in x], counts, width=width, label=split)
    ax.set_xticks([xi + width for xi in x])
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_ylabel("box count")
    ax.set_title("Class distribution per split")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(STATS_DIR, "class_distribution.png"), dpi=150)
    plt.close(fig)

    # --- box area distribution (train) ---
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(all_stats["train"]["box_areas"], bins=40, ax=ax)
    ax.set_xlabel("relative box area (w*h, normalized)")
    ax.set_title("Bounding box size distribution (train)")
    fig.tight_layout()
    fig.savefig(os.path.join(STATS_DIR, "box_area_distribution.png"), dpi=150)
    plt.close(fig)

    # --- boxes per image ---
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(all_stats["train"]["boxes_per_image"], bins=20, ax=ax, discrete=True)
    ax.set_xlabel("boxes per image")
    ax.set_title("Boxes-per-image distribution (train)")
    fig.tight_layout()
    fig.savefig(os.path.join(STATS_DIR, "boxes_per_image.png"), dpi=150)
    plt.close(fig)

    # --- summary json (drop raw lists, keep aggregates) ---
    summary = {}
    for split in SPLITS:
        s = all_stats[split]
        summary[split] = {
            "num_images": s["num_images"],
            "class_counts": s["class_counts"],
            "avg_boxes_per_image": (sum(s["boxes_per_image"]) / len(s["boxes_per_image"])
                                     if s["boxes_per_image"] else 0),
            "avg_box_area": (sum(s["box_areas"]) / len(s["box_areas"])
                              if s["box_areas"] else 0),
        }

    with open(os.path.join(STATS_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"\nCharts + summary saved -> {STATS_DIR}")
    print("Next: python 6_dataset_cleaner.py")


if __name__ == "__main__":
    main()
