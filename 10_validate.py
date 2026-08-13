"""
10_validate.py  (NEW)

Runs standard ultralytics validation on the held-out val (or test) split:
mAP50, mAP50-95, precision, recall, per-class breakdown, confusion matrix.

Usage:
    python 10_validate.py --weights runs/detect/weapon_detector/weights/best.pt
    python 10_validate.py --weights ... --split test
"""
import argparse
import json
import os

from ultralytics import YOLO

from config import AUGMENTED_DIR, REPORTS_DIR, CLASS_NAMES


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.6)
    return p.parse_args()


def main():
    args = parse_args()
    data_yaml = os.path.join(AUGMENTED_DIR, "data.yaml")

    model = YOLO(args.weights)
    metrics = model.val(
        data=data_yaml,
        split=args.split,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        plots=True,
        save_json=True,
    )

    summary = {
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
        "precision_mean": float(metrics.box.mp),
        "recall_mean": float(metrics.box.mr),
        "per_class": {},
    }
    for i, name in enumerate(CLASS_NAMES):
        try:
            summary["per_class"][name] = {
                "ap50": float(metrics.box.ap50[i]),
                "ap50_95": float(metrics.box.ap[i]),
            }
        except (IndexError, TypeError):
            pass

    os.makedirs(REPORTS_DIR, exist_ok=True)
    out_path = os.path.join(REPORTS_DIR, f"validation_{args.split}.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"\nSaved -> {out_path}")
    print(f"Plots saved under: {metrics.save_dir}")


if __name__ == "__main__":
    main()
