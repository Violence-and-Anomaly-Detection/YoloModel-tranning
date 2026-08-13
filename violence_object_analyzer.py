"""
Violence-Type Object Analyzer
------------------------------
Takes a video + your trained weapon YOLO model, and produces a single
aggregated JSON summary (NOT per-frame) with:
  - total unique persons seen in the video
  - unique count per weapon class (rifles, pistols, knives, etc.)
  - how many of those persons were "armed" with each weapon type
  - optional filtering by violence-type (e.g. "Shooting" -> only look at guns)

Core idea: use YOLO's built-in multi-object TRACKER (ByteTrack) instead of
plain detection. The tracker assigns a persistent track_id to each object
across frames, so the same person/gun appearing in 300 frames is still
counted once. We then take the union of unique track_ids per class.

Requirements:
    pip install ultralytics opencv-python

Usage:
    # Case 1: your model already has a "person" class + weapon classes
    python violence_object_analyzer.py \
        --video incident.mp4 \
        --weights weapon_detection_best01.pt \
        --activity Shooting \
        --out result.json

    # Case 2: your model has ONLY weapon classes, no person class
    # -> also load a general model (yolov8n.pt / yolo11n.pt) for person detection
    python violence_object_analyzer.py \
        --video incident.mp4 \
        --weights weapon_detection_best01.pt \
        --person-weights yolov8n.pt \
        --activity Shooting \
        --out result.json
"""

import argparse
import json
import cv2
from collections import defaultdict
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# 1. Map each violence type to which detected classes are "relevant".
#    Edit the right-hand lists to match the EXACT class names in your
#    weapon_detection_best01.pt (check with `YOLO('weapon_detection_best01.pt').names`)
# ---------------------------------------------------------------------------
ACTIVITY_RELEVANT_CLASSES = {
    "Shooting":              ["rifle", "pistol", "gun", "handgun", "shotgun"],
    "Stabbing / Weapon Attacks": ["knife", "sword", "blade"],
    "Fighting":              [],   # usually just persons, no weapon objects needed
    "Explosions":            ["explosive", "grenade", "bomb"],
    "Harassment / Riot":     ["stick", "bat", "bottle"],
    "Theft":                 ["bag", "phone", "wallet"],
}

PERSON_CLASS_NAMES = {"person"}          # class name(s) that represent a person
WEAPON_LIKE_DEFAULT = None                # if None -> treat every non-person class as a "weapon-like object"

# Max distance (as a fraction of frame diagonal) between a weapon's center
# and a person's box for us to say "this person is holding/near this weapon"
ASSOCIATION_DIST_RATIO = 0.12


def box_center(xyxy):
    x1, y1, x2, y2 = xyxy
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def point_in_box(px, py, xyxy, margin=0.0):
    x1, y1, x2, y2 = xyxy
    w, h = x2 - x1, y2 - y1
    return (x1 - margin * w) <= px <= (x2 + margin * w) and \
           (y1 - margin * h) <= py <= (y2 + margin * h)


def analyze_video(video_path, weapon_weights, person_weights=None,
                   activity=None, conf=0.35, imgsz=640, tracker="bytetrack.yaml",
                   sample_every=1):
    weapon_model = YOLO(weapon_weights)
    person_model = YOLO(person_weights) if person_weights else None

    cap = cv2.VideoCapture(video_path)
    frame_diag = ((cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920) ** 2 +
                   (cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080) ** 2) ** 0.5
    cap.release()
    dist_threshold = ASSOCIATION_DIST_RATIO * frame_diag

    relevant = None
    if activity and activity in ACTIVITY_RELEVANT_CLASSES:
        relevant = set(ACTIVITY_RELEVANT_CLASSES[activity])

    unique_ids_per_class = defaultdict(set)   # class_name -> {track_id, ...}
    armed_person_ids = defaultdict(set)       # weapon_class_name -> {person_track_id, ...}
    frame_idx = -1

    # --- pass 1: weapon model (tracked) ---
    weapon_stream = weapon_model.track(
        source=video_path, stream=True, persist=True,
        tracker=tracker, conf=conf, imgsz=imgsz, verbose=False
    )

    # --- pass 2 (optional): person model (tracked), run separately, aligned by frame index ---
    person_stream = None
    if person_model is not None:
        person_stream = person_model.track(
            source=video_path, stream=True, persist=True,
            tracker=tracker, conf=conf, imgsz=imgsz, classes=None, verbose=False
        )
        person_stream = iter(person_stream)

    for w_result in weapon_stream:
        frame_idx += 1
        if frame_idx % sample_every != 0:
            continue

        # --- collect weapon-model detections for this frame ---
        frame_persons = []   # (track_id, xyxy)
        frame_weapons = []   # (class_name, track_id, xyxy)

        if w_result.boxes is not None and w_result.boxes.id is not None:
            for box, tid, cls_idx in zip(
                w_result.boxes.xyxy.tolist(),
                w_result.boxes.id.tolist(),
                w_result.boxes.cls.tolist(),
            ):
                cls_name = weapon_model.names[int(cls_idx)]
                tid = int(tid)
                if cls_name in PERSON_CLASS_NAMES:
                    frame_persons.append((tid, box))
                    unique_ids_per_class["person"].add(tid)
                else:
                    if relevant is None or cls_name in relevant:
                        frame_weapons.append((cls_name, tid, box))
                        unique_ids_per_class[cls_name].add(tid)

        # --- collect person-model detections (if using a separate model) ---
        if person_stream is not None:
            try:
                p_result = next(person_stream)
            except StopIteration:
                p_result = None
            if p_result is not None and p_result.boxes is not None and p_result.boxes.id is not None:
                for box, tid, cls_idx in zip(
                    p_result.boxes.xyxy.tolist(),
                    p_result.boxes.id.tolist(),
                    p_result.boxes.cls.tolist(),
                ):
                    cls_name = person_model.names[int(cls_idx)]
                    if cls_name == "person":
                        tid = int(tid) + 1_000_000  # offset to avoid ID collisions with weapon model
                        frame_persons.append((tid, box))
                        unique_ids_per_class["person"].add(tid)

        # --- associate each weapon with the nearest person in this frame ---
        for cls_name, w_tid, w_box in frame_weapons:
            wx, wy = box_center(w_box)
            best_person, best_dist = None, None
            for p_tid, p_box in frame_persons:
                if point_in_box(wx, wy, p_box, margin=0.15):
                    best_person, best_dist = p_tid, 0
                    break
                px, py = box_center(p_box)
                d = ((wx - px) ** 2 + (wy - py) ** 2) ** 0.5
                if best_dist is None or d < best_dist:
                    best_person, best_dist = p_tid, d
            if best_person is not None and (best_dist == 0 or best_dist <= dist_threshold):
                armed_person_ids[cls_name].add(best_person)

    # ---------------------------------------------------------------------
    # Build final aggregated JSON (whole-video summary, not per-frame)
    # ---------------------------------------------------------------------
    total_persons = len(unique_ids_per_class.get("person", set()))
    weapon_counts = {
        cls: len(ids) for cls, ids in unique_ids_per_class.items() if cls != "person"
    }
    armed_counts = {cls: len(ids) for cls, ids in armed_person_ids.items()}
    all_armed_person_ids = set().union(*armed_person_ids.values()) if armed_person_ids else set()

    result = {
        "video": video_path,
        "activity_type": activity,
        "persons": total_persons,
        "objects": weapon_counts,          # e.g. {"rifle": 2, "pistol": 2}
        "armed_persons_by_weapon": armed_counts,  # e.g. {"rifle": 1, "pistol": 1}
        "total_armed_persons": len(all_armed_person_ids),  # e.g. "two shooters"
        "unarmed_persons": max(total_persons - len(all_armed_person_ids), 0),
    }
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--weights", required=True, help="weapon_detection_best01.pt")
    ap.add_argument("--person-weights", default=None,
                     help="only needed if --weights has NO 'person' class")
    ap.add_argument("--activity", default=None, choices=list(ACTIVITY_RELEVANT_CLASSES.keys()))
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default="result.json")
    args = ap.parse_args()

    result = analyze_video(
        video_path=args.video,
        weapon_weights=args.weights,
        person_weights=args.person_weights,
        activity=args.activity,
        conf=args.conf,
        imgsz=args.imgsz,
    )

    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
