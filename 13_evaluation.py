"""
13_evaluation.py

Produces a full evaluation report for a trained checkpoint:
  - mAP50 / mAP50-95, precision, recall (overall + per class)
  - confusion matrix (from ultralytics val plots)
  - inference speed benchmark (ms/image, FPS) on CPU and/or GPU
  - a single markdown report tying it all together

Usage:
    python 13_evaluation.py --weights runs/detect/weapon_detector/weights/best.pt
"""
import argparse
import json
import os
import time

import torch
from ultralytics import YOLO

from config import AUGMENTED_DIR, REPORTS_DIR, CLASS_NAMES


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--n-speed-runs", type=int, default=50)
    return p.parse_args()


def benchmark_speed(model, imgsz, n_runs, device):
    dummy = torch.zeros((1, 3, imgsz, imgsz))
    # warmup
    for _ in range(5):
        model.predict(dummy, imgsz=imgsz, device=device, verbose=False)
    start = time.time()
    for _ in range(n_runs):
        model.predict(dummy, imgsz=imgsz, device=device, verbose=False)
    elapsed = time.time() - start
    ms_per_image = (elapsed / n_runs) * 1000
    fps = 1000 / ms_per_image if ms_per_image > 0 else 0
    return ms_per_image, fps


def main():
    args = parse_args()
    os.makedirs(REPORTS_DIR, exist_ok=True)
    data_yaml = os.path.join(AUGMENTED_DIR, "data.yaml")

    model = YOLO(args.weights)

    print("Running validation on test split ...")
    metrics = model.val(data=data_yaml, split="test", imgsz=args.imgsz, plots=True)

    report = {
        "weights": args.weights,
        "overall": {
            "map50": float(metrics.box.map50),
            "map50_95": float(metrics.box.map),
            "precision_mean": float(metrics.box.mp),
            "recall_mean": float(metrics.box.mr),
        },
        "per_class": {},
        "speed": {},
    }
    for i, name in enumerate(CLASS_NAMES):
        try:
            report["per_class"][name] = {
                "ap50": float(metrics.box.ap50[i]),
                "ap50_95": float(metrics.box.ap[i]),
            }
        except (IndexError, TypeError):
            pass

    devices_to_test = ["cpu"]
    if torch.cuda.is_available():
        devices_to_test.append(0)

    for device in devices_to_test:
        print(f"Benchmarking speed on device={device} ...")
        ms, fps = benchmark_speed(model, args.imgsz, args.n_speed_runs, device)
        report["speed"][str(device)] = {"ms_per_image": ms, "fps": fps}

    json_path = os.path.join(REPORTS_DIR, "final_evaluation.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)

    # --- markdown report ---
    md = ["# Weapon Detection Model - Evaluation Report\n"]
    md.append(f"**Weights:** `{args.weights}`\n")
    md.append("## Overall metrics (test split)\n")
    md.append(f"| Metric | Value |\n|---|---|\n"
               f"| mAP@0.5 | {report['overall']['map50']:.4f} |\n"
               f"| mAP@0.5:0.95 | {report['overall']['map50_95']:.4f} |\n"
               f"| Mean precision | {report['overall']['precision_mean']:.4f} |\n"
               f"| Mean recall | {report['overall']['recall_mean']:.4f} |\n")

    md.append("\n## Per-class AP\n")
    md.append("| Class | AP@0.5 | AP@0.5:0.95 |\n|---|---|---|\n")
    for name, vals in report["per_class"].items():
        md.append(f"| {name} | {vals['ap50']:.4f} | {vals['ap50_95']:.4f} |\n")

    md.append("\n## Inference speed\n")
    md.append("| Device | ms/image | FPS |\n|---|---|---|\n")
    for device, vals in report["speed"].items():
        md.append(f"| {device} | {vals['ms_per_image']:.1f} | {vals['fps']:.1f} |\n")

    md.append(f"\nConfusion matrix / PR curves saved under: `{metrics.save_dir}`\n")

    md_path = os.path.join(REPORTS_DIR, "final_evaluation.md")
    with open(md_path, "w") as f:
        f.writelines(md)

    print(json.dumps(report, indent=2))
    print(f"\nJSON report -> {json_path}")
    print(f"Markdown report -> {md_path}")


if __name__ == "__main__":
    main()
