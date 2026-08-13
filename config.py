"""
config.py
Central configuration shared by every script in the pipeline.
Edit CLASS_NAMES / COCO_CLASS_MAP / YOLO2_CLASS_MAP after running
2_inspect_datasets.py so they match what's actually inside your zips.
"""

import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
RAW_DIR        = os.path.join(BASE_DIR, "data", "raw")
INTERIM_DIR    = os.path.join(BASE_DIR, "data", "interim")
PROCESSED_DIR  = os.path.join(BASE_DIR, "data", "processed")
RUNS_DIR       = os.path.join(BASE_DIR, "runs")
REPORTS_DIR    = os.path.join(BASE_DIR, "reports")

DATASET_1_ZIP  = os.path.join(RAW_DIR, "Guns_coco.zip")                  # COCO format
DATASET_2_ZIP  = os.path.join(RAW_DIR, "Yolo_Weapon_Detection_v9i.zip")  # YOLO format (Roboflow export)

DATASET_1_DIR      = os.path.join(INTERIM_DIR, "dataset1_coco")   # raw unzipped COCO
DATASET_2_DIR       = os.path.join(INTERIM_DIR, "dataset2_yolo")  # raw unzipped YOLO
DATASET_1_YOLO_DIR  = os.path.join(INTERIM_DIR, "dataset1_yolo")  # dataset1 converted to YOLO

MERGED_DIR     = os.path.join(PROCESSED_DIR, "1_merged")
CLEANED_DIR    = os.path.join(PROCESSED_DIR, "2_cleaned")
BALANCED_DIR   = os.path.join(PROCESSED_DIR, "3_balanced")
AUGMENTED_DIR  = os.path.join(PROCESSED_DIR, "4_augmented")   # <-- this is what 9_train.py trains on

# ---------------------------------------------------------------------------
# Unified class schema
# ---------------------------------------------------------------------------
# IMPORTANT: run 2_inspect_datasets.py first, look at the real class names in
# both datasets, then fill these mappings in. Keys = original class name
# (lowercased) as found in the source dataset, value = index into CLASS_NAMES.
CLASS_NAMES = ["pistol", "rifle", "knife"]  # <- unified target classes
NUM_CLASSES = len(CLASS_NAMES)

# Map from COCO category name (lowercased) -> unified class name
COCO_CLASS_MAP = {
    "gun": "pistol",
    "pistol": "pistol",
    "handgun": "pistol",
    "rifle": "rifle",
    "knife": "knife",
}

# Map from dataset-2's own YOLO class names (lowercased, from its data.yaml)
# -> unified class name
YOLO2_CLASS_MAP = {
    "pistol": "pistol",
    "gun": "pistol",
    "handgun": "pistol",
    "rifle": "rifle",
    "knife": "knife",
    "weapon": "pistol",  # example fallback, adjust after inspection
}

# ---------------------------------------------------------------------------
# Splits / misc
# ---------------------------------------------------------------------------
SPLITS = ["train", "val", "test"]
SPLIT_RATIOS = {"train": 0.8, "val": 0.15, "test": 0.05}
SEED = 42

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

for _d in [RAW_DIR, INTERIM_DIR, PROCESSED_DIR, RUNS_DIR, REPORTS_DIR]:
    os.makedirs(_d, exist_ok=True)
