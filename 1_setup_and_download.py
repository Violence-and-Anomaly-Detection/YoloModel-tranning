"""
1_setup_and_download.py

- Verifies the two source zips exist in data/raw/
- Installs required packages (safe to re-run)
- Unzips both datasets into data/interim/
- Prints top-level structure of each so you know what you're dealing with

Usage:
    python 1_setup_and_download.py
"""
import os
import subprocess
import sys
import zipfile

from config import (
    DATASET_1_ZIP, DATASET_2_ZIP,
    DATASET_1_DIR, DATASET_2_DIR,
    RAW_DIR,
)

REQUIRED_PACKAGES = [
    "ultralytics>=8.3.0",
    "opencv-python-headless",
    "albumentations",
    "ImageHash",
    "pandas",
    "matplotlib",
    "seaborn",
    "pyyaml",
    "tqdm",
    "scikit-learn",
    "requests",
    "Pillow",
]


def install_requirements():
    print("[1/3] Installing/verifying dependencies ...")
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "--break-system-packages", "-q",
        *REQUIRED_PACKAGES,
    ])
    print("      done.")


def check_zips():
    print("[2/3] Checking source zip files ...")
    missing = []
    for p in [DATASET_1_ZIP, DATASET_2_ZIP]:
        if not os.path.isfile(p):
            missing.append(p)
    if missing:
        print("      MISSING files:")
        for m in missing:
            print(f"        - {m}")
        print(f"      -> place your zip files in: {RAW_DIR}")
        sys.exit(1)
    print("      both zips found.")


def unzip(zip_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)
    return out_dir


def print_tree(root, max_depth=2, max_items=15):
    root = os.path.abspath(root)
    for dirpath, dirnames, filenames in os.walk(root):
        depth = dirpath[len(root):].count(os.sep)
        if depth > max_depth:
            dirnames[:] = []
            continue
        indent = "  " * depth
        print(f"{indent}{os.path.basename(dirpath) or dirpath}/")
        for f in filenames[:max_items]:
            print(f"{indent}  {f}")
        if len(filenames) > max_items:
            print(f"{indent}  ... (+{len(filenames) - max_items} more files)")


def main():
    install_requirements()
    check_zips()

    print("[3/3] Extracting datasets ...")
    unzip(DATASET_1_ZIP, DATASET_1_DIR)
    unzip(DATASET_2_ZIP, DATASET_2_DIR)

    print("\n=== Dataset 1 (COCO) structure ===")
    print_tree(DATASET_1_DIR)

    print("\n=== Dataset 2 (YOLO) structure ===")
    print_tree(DATASET_2_DIR)

    print("\nSetup complete. Next: python 2_inspect_datasets.py")


if __name__ == "__main__":
    main()
