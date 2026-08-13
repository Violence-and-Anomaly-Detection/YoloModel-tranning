"""
4_merge_datasets.py

Merges:
  - data/interim/dataset1_yolo/   (converted from COCO in step 3)
  - data/interim/dataset2_yolo/   (native YOLO dataset, remapped to unified classes)

into one dataset with train/val/test splits under data/processed/1_merged/,
plus a data.yaml ready for ultralytics.

Handles filename collisions by prefixing with the source dataset name.

Usage:
    python 4_merge_datasets.py
"""
import glob
import os
import random
import shutil

import yaml
from tqdm import tqdm

from config import (
    DATASET_1_YOLO_DIR, DATASET_2_DIR, MERGED_DIR,
    CLASS_NAMES, YOLO2_CLASS_MAP, SPLITS, SPLIT_RATIOS, SEED, IMG_EXTS,
)

random.seed(SEED)


def collect_flat_yolo(root):
    """dataset1_yolo is already a flat images/ + labels/ dir (no splits)."""
    img_dir = os.path.join(root, "images")
    lbl_dir = os.path.join(root, "labels")
    pairs = []
    for img_path in glob.glob(os.path.join(img_dir, "*")):
        if os.path.splitext(img_path)[1].lower() not in IMG_EXTS:
            continue
        base = os.path.splitext(os.path.basename(img_path))[0]
        lbl_path = os.path.join(lbl_dir, base + ".txt")
        if os.path.isfile(lbl_path):
            pairs.append((img_path, lbl_path))
    return pairs


def find_dataset2_yaml_and_classes():
    yaml_candidates = glob.glob(os.path.join(DATASET_2_DIR, "**", "data.yaml"), recursive=True)
    if not yaml_candidates:
        raise SystemExit("No data.yaml found in dataset 2 - check DATASET_2_DIR structure.")
    yaml_path = yaml_candidates[0]
    with open(yaml_path, "r") as f:
        y = yaml.safe_load(f)
    names = y.get("names", [])
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    return yaml_path, names


def collect_dataset2(root):
    """
    Roboflow-style YOLO exports usually look like:
        train/images, train/labels
        valid/images, valid/labels
        test/images,  test/labels
    Collect everything into one flat pool; we'll re-split ourselves for
    consistency with dataset 1 (keeps class balance controllable later).
    """
    pairs = []
    for split_dir in glob.glob(os.path.join(root, "*")):
        img_dir = os.path.join(split_dir, "images")
        lbl_dir = os.path.join(split_dir, "labels")
        if not (os.path.isdir(img_dir) and os.path.isdir(lbl_dir)):
            continue
        for img_path in glob.glob(os.path.join(img_dir, "*")):
            if os.path.splitext(img_path)[1].lower() not in IMG_EXTS:
                continue
            base = os.path.splitext(os.path.basename(img_path))[0]
            lbl_path = os.path.join(lbl_dir, base + ".txt")
            if os.path.isfile(lbl_path):
                pairs.append((img_path, lbl_path))
    return pairs


def remap_label_file(src_lbl_path, class_map_list, dst_lbl_path):
    """class_map_list: old_class_id -> unified_class_id (or None to drop)"""
    out_lines = []
    with open(src_lbl_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            old_id = int(parts[0])
            if old_id >= len(class_map_list) or class_map_list[old_id] is None:
                continue
            new_id = class_map_list[old_id]
            out_lines.append(" ".join([str(new_id)] + parts[1:]))
    with open(dst_lbl_path, "w") as f:
        f.write("\n".join(out_lines))


def split_pairs(pairs):
    pairs = pairs[:]
    random.shuffle(pairs)
    n = len(pairs)
    n_train = int(n * SPLIT_RATIOS["train"])
    n_val = int(n * SPLIT_RATIOS["val"])
    return {
        "train": pairs[:n_train],
        "val": pairs[n_train:n_train + n_val],
        "test": pairs[n_train + n_val:],
    }


def write_split(split_name, pairs, prefix, class_map_list=None):
    img_out = os.path.join(MERGED_DIR, split_name, "images")
    lbl_out = os.path.join(MERGED_DIR, split_name, "labels")
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(lbl_out, exist_ok=True)

    for img_path, lbl_path in tqdm(pairs, desc=f"{prefix}->{split_name}"):
        base = f"{prefix}_{os.path.splitext(os.path.basename(img_path))[0]}"
        ext = os.path.splitext(img_path)[1]
        dst_img = os.path.join(img_out, base + ext)
        dst_lbl = os.path.join(lbl_out, base + ".txt")
        shutil.copy2(img_path, dst_img)
        if class_map_list is None:
            shutil.copy2(lbl_path, dst_lbl)
        else:
            remap_label_file(lbl_path, class_map_list, dst_lbl)


def main():
    # dataset 1 (already remapped in step 3, ids already match CLASS_NAMES)
    d1_pairs = collect_flat_yolo(DATASET_1_YOLO_DIR)
    print(f"dataset 1 (COCO->YOLO): {len(d1_pairs)} image/label pairs")

    # dataset 2: build class id remap list based on its own data.yaml names
    yaml_path, d2_names = find_dataset2_yaml_and_classes()
    print(f"dataset 2 data.yaml: {yaml_path}")
    print(f"dataset 2 classes  : {d2_names}")

    class_map_list = []
    for name in d2_names:
        unified = YOLO2_CLASS_MAP.get(name.lower().strip())
        class_map_list.append(CLASS_NAMES.index(unified) if unified in CLASS_NAMES else None)

    dropped = [n for n, m in zip(d2_names, class_map_list) if m is None]
    if dropped:
        print("!! WARNING: these dataset-2 classes are unmapped and will be dropped:")
        for d in dropped:
            print(f"     - {d}")

    d2_pairs = collect_dataset2(DATASET_2_DIR)
    print(f"dataset 2 (native YOLO): {len(d2_pairs)} image/label pairs")

    if os.path.isdir(MERGED_DIR):
        shutil.rmtree(MERGED_DIR)

    d1_splits = split_pairs(d1_pairs)
    d2_splits = split_pairs(d2_pairs)

    for split in SPLITS:
        write_split(split, d1_splits[split], prefix="ds1", class_map_list=None)
        write_split(split, d2_splits[split], prefix="ds2", class_map_list=class_map_list)

    # write data.yaml
    data_yaml = {
        "path": MERGED_DIR,
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "names": {i: n for i, n in enumerate(CLASS_NAMES)},
    }
    with open(os.path.join(MERGED_DIR, "data.yaml"), "w") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)

    print(f"\nMerged dataset written to: {MERGED_DIR}")
    for split in SPLITS:
        n = len(glob.glob(os.path.join(MERGED_DIR, split, "images", "*")))
        print(f"  {split}: {n} images")
    print("\nNext: python 5_dataset_statistics.py")


if __name__ == "__main__":
    main()
