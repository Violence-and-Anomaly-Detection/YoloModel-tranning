"""
9_train.py  (UPDATED)

Trains a YOLO11 model on the final processed dataset (data/processed/4_augmented).

Model choice rationale (see also chat explanation):
  - YOLO11m (default): best accuracy/speed tradeoff for weapon detection.
    Small/medium objects (handguns, knives) benefit from the deeper backbone
    vs the 'n'/'s' variants, while still running real-time on a single GPU
    and reasonably on Jetson-class edge devices.
  - Use --model yolo11s.pt for edge/CPU deployment where latency > accuracy.
  - Use --model yolo11l.pt / yolo11x.pt if you have A100-class GPUs and want
    to squeeze out maximum mAP, e.g. for a benchmark/leaderboard submission.

Usage:
    python 9_train.py --model yolo11m.pt --epochs 150 --imgsz 640 --batch 16
    python 9_train.py --resume runs/detect/weapon_yolo11m/weights/last.pt
"""
import argparse
import os

from ultralytics import YOLO

from config import AUGMENTED_DIR, RUNS_DIR, CLASS_NAMES, SEED


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="yolo11m.pt",
                    help="base checkpoint: yolo11n/s/m/l/x.pt")
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--patience", type=int, default=25, help="early stopping patience")
    p.add_argument("--device", default="0", help="'0' for first GPU, 'cpu' for CPU")
    p.add_argument("--name", default="weapon_detector")
    p.add_argument("--resume", default=None, help="path to a .pt checkpoint to resume from")
    p.add_argument("--freeze", type=int, default=0,
                    help="freeze first N backbone layers (useful for small datasets)")
    return p.parse_args()


def main():
    args = parse_args()
    data_yaml = os.path.join(AUGMENTED_DIR, "data.yaml")
    if not os.path.isfile(data_yaml):
        raise SystemExit(f"data.yaml not found at {data_yaml} - run steps 1-8 first.")

    print(f"Classes: {CLASS_NAMES}")
    model = YOLO(args.resume if args.resume else args.model)

    train_kwargs = dict(
        data=data_yaml,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        device=args.device,
        project=RUNS_DIR,
        name=args.name,
        seed=SEED,
        # weapon-detection-relevant hyperparams:
        # slightly higher augmentation since real-world CCTV/bodycam footage
        # varies a lot in angle, lighting, distance
        mosaic=1.0,
        mixup=0.1,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=8.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        cos_lr=True,
        optimizer="AdamW",
        lr0=0.001,
        weight_decay=0.0005,
        label_smoothing=0.0,
        val=True,
        plots=True,
        exist_ok=True,
        resume=bool(args.resume),
    )
    if args.freeze > 0:
        train_kwargs["freeze"] = list(range(args.freeze))

    results = model.train(**train_kwargs)

    best_path = os.path.join(RUNS_DIR, args.name, "weights", "best.pt")
    print(f"\nTraining complete.")
    print(f"Best weights: {best_path}")
    print("Next: python 10_validate.py --weights " + best_path)


if __name__ == "__main__":
    main()
