"""
2_inspect_datasets.py

Inspects both raw datasets so you know:
- What class names actually exist in each (needed to fill in config.py's
  COCO_CLASS_MAP / YOLO2_CLASS_MAP)
- Image / annotation counts
- Any obvious structural issues (missing images, no annotation file, etc.)

Writes a JSON report to reports/dataset_inspection.json

Usage:
    python 2_inspect_datasets.py
"""
import glob
import json
import os

import yaml

from config import DATASET_1_DIR, DATASET_2_DIR, REPORTS_DIR, IMG_EXTS


def find_coco_json(root):
    candidates = glob.glob(os.path.join(root, "**", "*.json"), recursive=True)
    # heuristic: a real COCO file has "images", "annotations", "categories" keys
    for c in candidates:
        try:
            with open(c, "r") as f:
                data = json.load(f)
            if all(k in data for k in ("images", "annotations", "categories")):
                return c, data
        except Exception:
            continue
    return None, None


def inspect_coco(root):
    print(f"\n=== Inspecting COCO dataset: {root} ===")
    json_path, data = find_coco_json(root)
    if not json_path:
        print("  !! No valid COCO annotation json found.")
        return {"found": False}

    categories = {c["id"]: c["name"] for c in data["categories"]}
    ann_per_cat = {}
    for ann in data["annotations"]:
        name = categories.get(ann["category_id"], "unknown")
        ann_per_cat[name] = ann_per_cat.get(name, 0) + 1

    print(f"  annotation file : {json_path}")
    print(f"  images          : {len(data['images'])}")
    print(f"  annotations     : {len(data['annotations'])}")
    print(f"  categories      : {list(categories.values())}")
    print("  annotations per category:")
    for k, v in sorted(ann_per_cat.items(), key=lambda x: -x[1]):
        print(f"    {k:20s} {v}")

    return {
        "found": True,
        "json_path": json_path,
        "num_images": len(data["images"]),
        "num_annotations": len(data["annotations"]),
        "categories": list(categories.values()),
        "annotations_per_category": ann_per_cat,
    }


def inspect_yolo(root):
    print(f"\n=== Inspecting YOLO dataset: {root} ===")
    yaml_candidates = glob.glob(os.path.join(root, "**", "data.yaml"), recursive=True) + \
        glob.glob(os.path.join(root, "**", "*.yaml"), recursive=True)
    class_names = []
    yaml_path = None
    if yaml_candidates:
        yaml_path = yaml_candidates[0]
        with open(yaml_path, "r") as f:
            y = yaml.safe_load(f)
        class_names = y.get("names", [])
        if isinstance(class_names, dict):
            class_names = [class_names[k] for k in sorted(class_names)]
        print(f"  data.yaml       : {yaml_path}")
        print(f"  classes         : {class_names}")
    else:
        print("  !! No data.yaml found, will infer class ids from label files only.")

    label_files = glob.glob(os.path.join(root, "**", "*.txt"), recursive=True)
    image_files = [p for p in glob.glob(os.path.join(root, "**", "*"), recursive=True)
                   if os.path.splitext(p)[1].lower() in IMG_EXTS]

    ann_per_class = {}
    total_boxes = 0
    for lf in label_files:
        try:
            with open(lf, "r") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    cls_id = int(line.split()[0])
                    name = class_names[cls_id] if cls_id < len(class_names) else f"class_{cls_id}"
                    ann_per_class[name] = ann_per_class.get(name, 0) + 1
                    total_boxes += 1
        except Exception:
            continue

    print(f"  label files     : {len(label_files)}")
    print(f"  image files     : {len(image_files)}")
    print(f"  total boxes     : {total_boxes}")
    print("  boxes per class:")
    for k, v in sorted(ann_per_class.items(), key=lambda x: -x[1]):
        print(f"    {k:20s} {v}")

    return {
        "found": True,
        "yaml_path": yaml_path,
        "class_names": class_names,
        "num_label_files": len(label_files),
        "num_images": len(image_files),
        "total_boxes": total_boxes,
        "boxes_per_class": ann_per_class,
    }


def main():
    os.makedirs(REPORTS_DIR, exist_ok=True)
    report = {
        "dataset_1_coco": inspect_coco(DATASET_1_DIR),
        "dataset_2_yolo": inspect_yolo(DATASET_2_DIR),
    }
    out_path = os.path.join(REPORTS_DIR, "dataset_inspection.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nReport saved -> {out_path}")
    print("\n>>> ACTION REQUIRED: open config.py and fill in COCO_CLASS_MAP / "
          "YOLO2_CLASS_MAP using the class names printed above, then run "
          "3_convert_coco_to_yolo.py")


if __name__ == "__main__":
    main()
