# Weapon Detection Pipeline (YOLO11)

End-to-end pipeline: two raw datasets -> merged/cleaned/balanced/augmented
YOLO dataset -> trained model -> validation -> inference -> security
alerting -> final evaluation report.

## 0. Setup

```
mkdir -p data/raw
# put Guns_coco.zip and Yolo_Weapon_Detection_v9i.zip inside data/raw/
pip install -r requirements.txt --break-system-packages
```

## Pipeline order

| Step | Script | What it does |
|---|---|---|
| 1 | `1_setup_and_download.py` | installs deps, unzips both datasets |
| 2 | `2_inspect_datasets.py` | prints real class names/counts -> **you edit `config.py`'s class maps based on this output** |
| 3 | `3_convert_coco_to_yolo.py` | converts `Guns_coco.zip` (COCO) to YOLO txt labels |
| 4 | `4_merge_datasets.py` | merges both datasets into one train/val/test YOLO dataset + `data.yaml` |
| 5 | `5_dataset_statistics.py` | class distribution, bbox size, resolution charts |
| 6 | `6_dataset_cleaner.py` | drops corrupt/duplicate images, fixes invalid boxes |
| 7 | `7_dataset_balancer.py` | oversamples minority classes (train split only) |
| 8 | `8_dataset_augmentation.py` | bbox-safe augmentation (brightness, blur, occlusion, grayscale for CCTV realism) |
| 9 | `9_train.py` | trains YOLO11 |
| 10 | `10_validate.py` | mAP/precision/recall on val or test |
| 11 | `11_inference.py` | run detection on images/video/webcam/RTSP |
| 12 | `12_security_analyst.py` | turns raw detections into de-duplicated, persistence-gated alerts |
| 13 | `13_evaluation.py` | final report: metrics + speed benchmark + markdown summary |

Run in order:

```bash
python 1_setup_and_download.py
python 2_inspect_datasets.py
# --> edit config.py: COCO_CLASS_MAP, YOLO2_CLASS_MAP, CLASS_NAMES
python 3_convert_coco_to_yolo.py
python 4_merge_datasets.py
python 5_dataset_statistics.py
python 6_dataset_cleaner.py
python 7_dataset_balancer.py
python 8_dataset_augmentation.py
python 9_train.py --model yolo11m.pt --epochs 150 --imgsz 640 --batch 16
python 10_validate.py --weights runs/detect/weapon_detector/weights/best.pt
python 11_inference.py --weights runs/detect/weapon_detector/weights/best.pt --source path/to/video.mp4
python 12_security_analyst.py --log runs/inference/detections_log.jsonl
python 13_evaluation.py --weights runs/detect/weapon_detector/weights/best.pt
```

## Model choice: why YOLO11m

| Model | Params | Relative speed | Best for |
|---|---|---|---|
| YOLO11n | ~2.6M | fastest | tiny edge devices, lowest accuracy |
| YOLO11s | ~9.4M | fast | Jetson/CPU-only deployment, decent accuracy |
| **YOLO11m** | **~20M** | **balanced** | **best accuracy/speed tradeoff — recommended default** |
| YOLO11l | ~25M | slower | GPU server deployment, higher accuracy |
| YOLO11x | ~57M | slowest | max accuracy, offline benchmarking only |

For weapon detection specifically: guns and knives are frequently **small
objects at a distance** in CCTV/bodycam footage, and false negatives are far
costlier than false positives in a security context. YOLO11m's deeper
backbone gives a meaningful mAP bump over the `s` variant on small-object
tasks while still running real-time (~30+ FPS) on a single modern GPU, and
it's practical to fine-tune on a mid-size (few-thousand-image) merged
dataset like this one without overfitting the way `l`/`x` variants can.

Switch to `yolo11s.pt` in step 9 if you need to deploy on CPU/edge hardware,
or `yolo11l.pt`/`yolo11x.pt` if this is purely a GPU-server deployment and
you want to push mAP as far as possible.

## Notes

- `config.py` is the single source of truth for paths and class mappings —
  every script imports from it.
- Val/test splits are never augmented or oversampled, only the train split
  is (steps 7-8), so your evaluation numbers stay honest.
- `12_security_analyst.py` is a rules/alerting layer on top of the model's
  output (confidence gating, temporal persistence to cut false-positive
  alerts, severity scoring, cooldown, optional webhook) — it doesn't touch
  the model itself.
