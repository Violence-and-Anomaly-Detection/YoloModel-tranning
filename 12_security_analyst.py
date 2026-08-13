"""
12_security_analyst.py

Consumes the detection log produced by 11_inference.py and turns raw
per-frame detections into actionable security alerts. Raw single-frame
detections are noisy (a false positive on one frame shouldn't page a
guard), so this applies:

  - confidence gating
  - temporal persistence: a class must be detected in N of the last M
    frames before it's promoted to an alert (cuts false positives a lot
    on flickery single-frame detections)
  - per-class threat weighting (e.g. "rifle" > "knife" in severity)
  - alert de-duplication / cooldown so one sustained detection doesn't
    spam 30 alerts/second
  - writes structured alerts to reports/alerts.jsonl and prints them;
    optionally POSTs to a webhook (e.g. Slack/PagerDuty/your own backend)

This script does NOT do anything with the underlying detection model or
weapon information itself, it's a rules layer over already-produced
bounding-box results, i.e. the "so what do we do about it" logic.

Usage:
    python 12_security_analyst.py --log runs/inference/detections_log.jsonl
    python 12_security_analyst.py --log ... --webhook https://hooks.example.com/alert
"""
import argparse
import json
import os
import time
from collections import deque

import requests

from config import REPORTS_DIR, CLASS_NAMES

THREAT_WEIGHTS = {
    # tune to your policy; higher = more severe
    "rifle": 3,
    "pistol": 2,
    "knife": 1,
}

PERSISTENCE_WINDOW = 10      # look at last N frames
PERSISTENCE_MIN_HITS = 4     # class must appear in at least this many of them
MIN_CONFIDENCE = 0.45
ALERT_COOLDOWN_SEC = 15      # don't re-alert the same class more than this often


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--log", required=True, help="path to detections_log.jsonl from 11_inference.py")
    p.add_argument("--webhook", default=None, help="optional URL to POST alerts to")
    p.add_argument("--out", default=os.path.join(REPORTS_DIR, "alerts.jsonl"))
    return p.parse_args()


def severity_for(class_name, confidence):
    weight = THREAT_WEIGHTS.get(class_name, 1)
    score = weight * confidence
    if score >= 2.0:
        return "CRITICAL"
    if score >= 1.0:
        return "HIGH"
    return "MEDIUM"


def send_webhook(url, alert):
    try:
        requests.post(url, json=alert, timeout=3)
    except Exception as e:
        print(f"  !! webhook failed: {e}")


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    recent_by_class = {c: deque(maxlen=PERSISTENCE_WINDOW) for c in CLASS_NAMES}
    last_alert_time = {c: 0.0 for c in CLASS_NAMES}

    alert_f = open(args.out, "a")

    with open(args.log, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            frame_classes_seen = set()

            for det in entry["detections"]:
                if det["confidence"] < MIN_CONFIDENCE:
                    continue
                frame_classes_seen.add(det["class_name"])

            for cls in CLASS_NAMES:
                recent_by_class[cls].append(1 if cls in frame_classes_seen else 0)

            for cls in CLASS_NAMES:
                hits = sum(recent_by_class[cls])
                if hits < PERSISTENCE_MIN_HITS:
                    continue

                now = entry.get("timestamp", time.time())
                if now - last_alert_time[cls] < ALERT_COOLDOWN_SEC:
                    continue  # still in cooldown

                # best matching detection this frame for confidence/bbox context
                matches = [d for d in entry["detections"] if d["class_name"] == cls]
                best = max(matches, key=lambda d: d["confidence"]) if matches else None
                confidence = best["confidence"] if best else 0.0

                alert = {
                    "alert_time": now,
                    "frame": entry["frame"],
                    "source": entry.get("source_path"),
                    "class_name": cls,
                    "confidence": confidence,
                    "persistence_hits": f"{hits}/{PERSISTENCE_WINDOW}",
                    "severity": severity_for(cls, confidence),
                    "bbox_xyxy": best["xyxy"] if best else None,
                }

                alert_f.write(json.dumps(alert) + "\n")
                alert_f.flush()
                print(f"[ALERT][{alert['severity']}] {cls} conf={confidence:.2f} "
                      f"frame={entry['frame']} persistence={alert['persistence_hits']}")

                if args.webhook:
                    send_webhook(args.webhook, alert)

                last_alert_time[cls] = now

    alert_f.close()
    print(f"\nAlerts written -> {args.out}")


if __name__ == "__main__":
    main()
