"""
11_inference.py

Runs weapon detection inference on an image, a folder of images, a video
file, or a live webcam/RTSP stream, and saves annotated output + a JSON log
of detections (consumed by 12_security_analyst.py).

Usage:
    python 11_inference.py --weights runs/detect/weapon_detector/weights/best.pt \
        --source path/to/image_or_video_or_folder --conf 0.4

    python 11_inference.py --weights ... --source 0          # webcam
    python 11_inference.py --weights ... --source rtsp://... # camera stream
"""
import argparse
import json
import os
import time

from ultralytics import YOLO

from config import RUNS_DIR, CLASS_NAMES


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--source", required=True,
                    help="image path, folder, video path, '0' for webcam, or stream URL")
    p.add_argument("--conf", type=float, default=0.4)
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--save-dir", default=os.path.join(RUNS_DIR, "inference"))
    p.add_argument("--stream", action="store_true",
                    help="process as a continuous stream (webcam/RTSP), yields results live")
    return p.parse_args()


def detections_to_dict(result):
    dets = []
    for box in result.boxes:
        cls_id = int(box.cls.item())
        dets.append({
            "class_id": cls_id,
            "class_name": CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else str(cls_id),
            "confidence": float(box.conf.item()),
            "xyxy": [float(v) for v in box.xyxy[0].tolist()],
        })
    return dets


def main():
    args = parse_args()
    model = YOLO(args.weights)
    os.makedirs(args.save_dir, exist_ok=True)

    log_path = os.path.join(args.save_dir, "detections_log.jsonl")
    log_f = open(log_path, "a")

    source = 0 if args.source == "0" else args.source

    results_gen = model.predict(
        source=source,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        save=True,
        project=args.save_dir,
        name="predict",
        exist_ok=True,
        stream=True,  # generator, memory-safe for video/webcam
        verbose=False,
    )

    frame_idx = 0
    for result in results_gen:
        dets = detections_to_dict(result)
        entry = {
            "frame": frame_idx,
            "timestamp": time.time(),
            "source_path": getattr(result, "path", str(source)),
            "detections": dets,
        }
        log_f.write(json.dumps(entry) + "\n")
        log_f.flush()

        if dets:
            names = ", ".join(f"{d['class_name']}:{d['confidence']:.2f}" for d in dets)
            print(f"[frame {frame_idx}] {len(dets)} detection(s) -> {names}")

        frame_idx += 1

    log_f.close()
    print(f"\nAnnotated output -> {os.path.join(args.save_dir, 'predict')}")
    print(f"Detection log     -> {log_path}")
    print("Feed this log into: python 12_security_analyst.py --log " + log_path)


if __name__ == "__main__":
    main()
