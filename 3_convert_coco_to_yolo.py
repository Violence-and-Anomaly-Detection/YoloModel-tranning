"""
3_convert_coco_to_yolo.py

Converts dataset 1 (COCO json) into YOLO-format txt labels, remapped onto
the unified CLASS_NAMES defined in config.py.

Output layout:
    data/interim/dataset1_yolo/
        images/<filename>
        labels/<filename>.txt

Usage:
    python 3_convert_coco_to_yolo.py
"""
import json
import os
import shutil

from tqdm import tqdm

from config import (
    DATASET_1_DIR, DATASET_1_YOLO_DIR,
    CLASS_NAMES, COCO_CLASS_MAP,
)
from importlib import import_module

inspect_mod = import_module("2_inspect_datasets")


def coco_to_yolo_box(box, img_w, img_h):
    x, y, w, h = box
    cx = (x + w / 2) / img_w
    cy = (y + h / 2) / img_h
    return cx, cy, w / img_w, h / img_h


def main():
    json_path, data = inspect_mod.find_coco_json(DATASET_1_DIR)
    if not json_path:
        raise SystemExit("No COCO json found in dataset 1 - run 2_inspect_datasets.py first.")

    print(f"Using annotation file: {json_path}")

    cat_id_to_name = {c["id"]: c["name"].lower().strip() for c in data["categories"]}

    unmapped = {n for n in cat_id_to_name.values() if n not in COCO_CLASS_MAP}
    if unmapped:
        print("!! WARNING: the following COCO categories have no entry in "
              "config.COCO_CLASS_MAP and will be SKIPPED:")
        for u in sorted(unmapped):
            print(f"     - {u}")
        print("   Add them to COCO_CLASS_MAP in config.py if they matter.\n")

    images_by_id = {img["id"]: img for img in data["images"]}
    anns_by_image = {}
    for ann in data["annotations"]:
        anns_by_image.setdefault(ann["image_id"], []).append(ann)

    img_root_candidates = [
        os.path.dirname(json_path),
        os.path.join(os.path.dirname(json_path), "images"),
        DATASET_1_DIR,
    ]

    out_img_dir = os.path.join(DATASET_1_YOLO_DIR, "images")
    out_lbl_dir = os.path.join(DATASET_1_YOLO_DIR, "labels")
    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_lbl_dir, exist_ok=True)

    converted, missing_img, empty = 0, 0, 0

    for img_id, img_info in tqdm(images_by_id.items(), desc="Converting"):
        fname = img_info["file_name"]
        w, h = img_info["width"], img_info["height"]

        src_path = None
        for root in img_root_candidates:
            candidate = os.path.join(root, fname)
            if os.path.isfile(candidate):
                src_path = candidate
                break
            candidate = os.path.join(root, os.path.basename(fname))
            if os.path.isfile(candidate):
                src_path = candidate
                break
        if src_path is None:
            missing_img += 1
            continue

        lines = []
        for ann in anns_by_image.get(img_id, []):
            cat_name = cat_id_to_name.get(ann["category_id"], "")
            unified_name = COCO_CLASS_MAP.get(cat_name)
            if unified_name is None or unified_name not in CLASS_NAMES:
                continue
            cls_id = CLASS_NAMES.index(unified_name)
            cx, cy, bw, bh = coco_to_yolo_box(ann["bbox"], w, h)
            # clip to [0,1] to guard against slightly out-of-range coco boxes
            cx, cy, bw, bh = (min(max(v, 0.0), 1.0) for v in (cx, cy, bw, bh))
            lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        if not lines:
            empty += 1
            # still copy the image; it becomes a valid "background" example
            # unless you'd rather skip these entirely (uncomment next line)
            # continue

        base = os.path.splitext(os.path.basename(fname))[0]
        dst_img = os.path.join(out_img_dir, os.path.basename(fname))
        shutil.copy2(src_path, dst_img)
        with open(os.path.join(out_lbl_dir, base + ".txt"), "w") as f:
            f.write("\n".join(lines))

        converted += 1

    print(f"\nConverted images : {converted}")
    print(f"Missing images   : {missing_img}")
    print(f"Images w/ 0 boxes: {empty}")
    print(f"Output           : {DATASET_1_YOLO_DIR}")
    print("\nNext: python 4_merge_datasets.py")


if __name__ == "__main__":
    main()
