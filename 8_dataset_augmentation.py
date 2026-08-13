"""
8_dataset_augmentation.py  (NEW)

Applies bounding-box-safe augmentations to the TRAIN split only, generating
extra variety on top of the balancing step (lighting/weather/angle changes
that YOLO's own built-in mosaic/hsv augmentation during training won't fully
cover, e.g. simulated low-light CCTV footage, motion blur, occlusion).

For each source image, generates N_AUGS_PER_IMAGE augmented copies.
Val/test are copied through unchanged (never augment eval data).

Usage:
    python 8_dataset_augmentation.py
"""
import glob
import os
import shutil

import albumentations as A
import cv2
from tqdm import tqdm

from config import BALANCED_DIR, AUGMENTED_DIR, SPLITS

N_AUGS_PER_IMAGE = 2

transform = A.Compose(
    [
        A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.6),
        A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=25, val_shift_limit=20, p=0.4),
        A.ToGray(p=0.08),  # simulate grayscale CCTV cameras
        A.RandomGamma(gamma_limit=(70, 130), p=0.3),
        A.MotionBlur(blur_limit=5, p=0.15),
        A.GaussNoise(std_range=(0.02, 0.08), p=0.2),
        A.RandomFog(fog_coef_range=(0.05, 0.2), p=0.05),
        A.CLAHE(p=0.15),
        A.Affine(scale=(0.85, 1.15), translate_percent=(-0.05, 0.05),
                 rotate=(-8, 8), p=0.5),
        A.HorizontalFlip(p=0.5),
        A.CoarseDropout(num_holes_range=(1, 4), hole_height_range=(0.02, 0.08),
                         hole_width_range=(0.02, 0.08), p=0.2),  # simulate partial occlusion
    ],
    bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"], min_visibility=0.3),
)


def read_yolo_labels(lbl_path):
    boxes, labels = [], []
    if not os.path.isfile(lbl_path):
        return boxes, labels
    with open(lbl_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            cls_id = int(parts[0])
            box = [float(p) for p in parts[1:]]
            boxes.append(box)
            labels.append(cls_id)
    return boxes, labels


def write_yolo_labels(lbl_path, boxes, labels):
    lines = [f"{cls} {' '.join(f'{v:.6f}' for v in box)}" for cls, box in zip(labels, boxes)]
    with open(lbl_path, "w") as f:
        f.write("\n".join(lines))


def augment_train():
    img_dir = os.path.join(BALANCED_DIR, "train", "images")
    lbl_dir = os.path.join(BALANCED_DIR, "train", "labels")
    out_img_dir = os.path.join(AUGMENTED_DIR, "train", "images")
    out_lbl_dir = os.path.join(AUGMENTED_DIR, "train", "labels")
    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_lbl_dir, exist_ok=True)

    img_paths = glob.glob(os.path.join(img_dir, "*"))
    for img_path in tqdm(img_paths, desc="augment:train"):
        base = os.path.splitext(os.path.basename(img_path))[0]
        ext = os.path.splitext(img_path)[1]
        lbl_path = os.path.join(lbl_dir, base + ".txt")

        # always keep the untouched original
        shutil.copy2(img_path, os.path.join(out_img_dir, base + ext))
        if os.path.isfile(lbl_path):
            shutil.copy2(lbl_path, os.path.join(out_lbl_dir, base + ".txt"))

        image = cv2.imread(img_path)
        if image is None:
            continue
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        boxes, labels = read_yolo_labels(lbl_path)
        if not boxes:
            continue

        for k in range(N_AUGS_PER_IMAGE):
            try:
                result = transform(image=image, bboxes=boxes, class_labels=labels)
            except Exception:
                continue
            if not result["bboxes"]:
                continue  # all boxes got augmented out of frame, skip
            aug_img = cv2.cvtColor(result["image"], cv2.COLOR_RGB2BGR)
            new_base = f"{base}_aug{k}"
            cv2.imwrite(os.path.join(out_img_dir, new_base + ext), aug_img)
            write_yolo_labels(os.path.join(out_lbl_dir, new_base + ".txt"),
                               result["bboxes"], result["class_labels"])


def copy_split_unchanged(split):
    src_img = os.path.join(BALANCED_DIR, split, "images")
    src_lbl = os.path.join(BALANCED_DIR, split, "labels")
    dst_img = os.path.join(AUGMENTED_DIR, split, "images")
    dst_lbl = os.path.join(AUGMENTED_DIR, split, "labels")
    if os.path.isdir(src_img):
        shutil.copytree(src_img, dst_img, dirs_exist_ok=True)
    if os.path.isdir(src_lbl):
        shutil.copytree(src_lbl, dst_lbl, dirs_exist_ok=True)


def main():
    if os.path.isdir(AUGMENTED_DIR):
        shutil.rmtree(AUGMENTED_DIR)

    augment_train()
    for split in ["val", "test"]:
        copy_split_unchanged(split)

    src_yaml = os.path.join(BALANCED_DIR, "data.yaml")
    if os.path.isfile(src_yaml):
        import yaml
        with open(src_yaml) as f:
            y = yaml.safe_load(f)
        y["path"] = AUGMENTED_DIR
        with open(os.path.join(AUGMENTED_DIR, "data.yaml"), "w") as f:
            yaml.safe_dump(y, f, sort_keys=False)

    n_train = len(glob.glob(os.path.join(AUGMENTED_DIR, "train", "images", "*")))
    print(f"\nFinal training-ready dataset -> {AUGMENTED_DIR}  ({n_train} train images)")
    print("Next: python 9_train.py")


if __name__ == "__main__":
    main()
