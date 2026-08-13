"""
6_dataset_cleaner.py  (NEW)

Cleans the merged dataset:
  - removes corrupt / unreadable images
  - removes exact duplicate images (perceptual hash)
  - fixes / drops invalid YOLO boxes (out of [0,1] range, zero width/height,
    invalid class id)
  - removes orphan labels (no matching image) and orphan images (no label ->
    kept as background only if KEEP_BACKGROUND_IMAGES=True)

Reads from MERGED_DIR, writes cleaned copy to CLEANED_DIR.

Usage:
    python 6_dataset_cleaner.py
"""
import glob
import os
import shutil

import imagehash
from PIL import Image
from tqdm import tqdm

from config import MERGED_DIR, CLEANED_DIR, CLASS_NAMES, SPLITS

KEEP_BACKGROUND_IMAGES = False  # set True to keep images with zero valid boxes


def is_readable_image(path):
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False


def clean_label_lines(lbl_path):
    """Returns list of valid, clipped YOLO lines."""
    valid = []
    if not os.path.isfile(lbl_path):
        return valid
    with open(lbl_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 5:
                continue
            try:
                cls_id = int(parts[0])
                cx, cy, w, h = (float(p) for p in parts[1:])
            except ValueError:
                continue
            if not (0 <= cls_id < len(CLASS_NAMES)):
                continue
            if w <= 0 or h <= 0:
                continue
            cx, cy = min(max(cx, 0.0), 1.0), min(max(cy, 0.0), 1.0)
            w, h = min(w, 1.0), min(h, 1.0)
            valid.append(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return valid


def clean_split(split):
    img_dir = os.path.join(MERGED_DIR, split, "images")
    lbl_dir = os.path.join(MERGED_DIR, split, "labels")
    out_img_dir = os.path.join(CLEANED_DIR, split, "images")
    out_lbl_dir = os.path.join(CLEANED_DIR, split, "labels")
    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_lbl_dir, exist_ok=True)

    seen_hashes = set()
    stats = {"total": 0, "corrupt": 0, "duplicate": 0, "no_valid_boxes": 0, "kept": 0}

    img_paths = sorted(glob.glob(os.path.join(img_dir, "*")))
    for img_path in tqdm(img_paths, desc=f"clean:{split}"):
        stats["total"] += 1
        base = os.path.splitext(os.path.basename(img_path))[0]
        lbl_path = os.path.join(lbl_dir, base + ".txt")

        if not is_readable_image(img_path):
            stats["corrupt"] += 1
            continue

        try:
            with Image.open(img_path) as im:
                h = imagehash.average_hash(im)
        except Exception:
            stats["corrupt"] += 1
            continue

        if h in seen_hashes:
            stats["duplicate"] += 1
            continue
        seen_hashes.add(h)

        valid_lines = clean_label_lines(lbl_path)
        if not valid_lines and not KEEP_BACKGROUND_IMAGES:
            stats["no_valid_boxes"] += 1
            continue

        ext = os.path.splitext(img_path)[1]
        shutil.copy2(img_path, os.path.join(out_img_dir, base + ext))
        with open(os.path.join(out_lbl_dir, base + ".txt"), "w") as f:
            f.write("\n".join(valid_lines))
        stats["kept"] += 1

    return stats


def main():
    if os.path.isdir(CLEANED_DIR):
        shutil.rmtree(CLEANED_DIR)

    all_stats = {}
    for split in SPLITS:
        all_stats[split] = clean_split(split)

    # copy data.yaml pointing at cleaned dir
    src_yaml = os.path.join(MERGED_DIR, "data.yaml")
    if os.path.isfile(src_yaml):
        import yaml
        with open(src_yaml) as f:
            y = yaml.safe_load(f)
        y["path"] = CLEANED_DIR
        with open(os.path.join(CLEANED_DIR, "data.yaml"), "w") as f:
            yaml.safe_dump(y, f, sort_keys=False)

    print("\n=== Cleaning summary ===")
    for split, s in all_stats.items():
        print(f"{split}: {s}")
    print(f"\nCleaned dataset -> {CLEANED_DIR}")
    print("Next: python 7_dataset_balancer.py")


if __name__ == "__main__":
    main()
