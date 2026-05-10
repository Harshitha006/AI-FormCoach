"""
collect_data.py — Pose Data Collector
---------------------------------------
Records labelled pose keypoints to a CSV file for training the ML classifier.

How it works:
  1. You pick an exercise label (e.g. "squat")
  2. The script opens your webcam and shows the skeleton overlay
  3. Press SPACE to start/stop recording frames for that label
  4. Frames are saved as rows in data/pose_data.csv
  5. Repeat for each exercise + "unknown" (standing still, walking around)

Target: 300–500 frames per class minimum. More = better.

Run:
    python collect_data.py

Controls:
    SPACE  — toggle recording on/off
    Q      — quit and save
    1–6    — switch label (1=squat 2=push_up 3=bicep_curl 4=lunge 5=shoulder_press 6=unknown)
"""

import cv2
import csv
import time
import mediapipe as mp
import numpy as np
from pathlib import Path
from pose_engine import PoseEngine, LM

DATA_DIR  = Path("data")
DATA_FILE = DATA_DIR / "pose_data.csv"

LABELS = {
    "1": "squat",
    "2": "push_up",
    "3": "bicep_curl",
    "4": "lunge",
    "5": "shoulder_press",
    "6": "unknown",
}

# ── Feature extraction ────────────────────────────────────────────────────────

# Landmark indices we actually use as features (subset of all 33)
FEATURE_LANDMARKS = [
    LM["left_shoulder"],  LM["right_shoulder"],
    LM["left_elbow"],     LM["right_elbow"],
    LM["left_wrist"],     LM["right_wrist"],
    LM["left_hip"],       LM["right_hip"],
    LM["left_knee"],      LM["right_knee"],
    LM["left_ankle"],     LM["right_ankle"],
]

# Each landmark contributes x, y, visibility → 12 × 3 = 36 raw features
# Plus 11 joint angles = 47 total features per frame
N_LANDMARKS = len(FEATURE_LANDMARKS)
FEATURE_COLS = (
    [f"lm{i}_{ax}" for i in range(N_LANDMARKS) for ax in ("x", "y", "v")]
    + ["angle_left_elbow", "angle_right_elbow",
       "angle_left_shoulder", "angle_right_shoulder",
       "angle_left_hip", "angle_right_hip",
       "angle_left_knee", "angle_right_knee",
       "angle_left_ankle", "angle_right_ankle",
       "angle_back"]
)


def extract_features(landmarks, angles, frame_w: int, frame_h: int) -> list:
    """
    Extract a flat feature vector from MediaPipe landmarks + JointAngles.
    Coordinates are normalised to [0,1] relative to the frame.
    Returns a list of floats ready to write as a CSV row.
    """
    features = []

    # Landmark x, y, visibility
    for idx in FEATURE_LANDMARKS:
        lm = landmarks[idx]
        features.extend([
            lm.x,           # already normalised 0-1
            lm.y,
            lm.visibility,
        ])

    # Joint angles (use 0.0 for None)
    features.extend([
        angles.left_elbow    or 0.0,
        angles.right_elbow   or 0.0,
        angles.left_shoulder or 0.0,
        angles.right_shoulder or 0.0,
        angles.left_hip      or 0.0,
        angles.right_hip     or 0.0,
        angles.left_knee     or 0.0,
        angles.right_knee    or 0.0,
        angles.left_ankle    or 0.0,
        angles.right_ankle   or 0.0,
        angles.back_angle    or 0.0,
    ])

    return features


def get_existing_counts() -> dict:
    """Read existing CSV and return frame counts per label."""
    counts = {label: 0 for label in LABELS.values()}
    if not DATA_FILE.exists():
        return counts
    with open(DATA_FILE, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            label = row.get("label", "")
            if label in counts:
                counts[label] += 1
    return counts


def draw_ui(frame, label: str, recording: bool, counts: dict, fps: float):
    h, w = frame.shape[:2]

    # Top bar
    bar_color = (0, 60, 200) if recording else (30, 30, 30)
    overlay   = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 52), bar_color, -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    rec_dot = "● REC" if recording else "○ READY"
    cv2.putText(frame, f"{rec_dot}  |  Label: {label.upper()}  |  {fps:.0f} fps",
                (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 80, 255) if recording else (180, 180, 180), 2, cv2.LINE_AA)

    # Counts panel bottom-left
    y = h - 10 - len(counts) * 24
    cv2.rectangle(frame, (0, y - 8), (220, h), (20, 20, 20), -1)
    for i, (lbl, cnt) in enumerate(counts.items()):
        color = (0, 220, 120) if cnt >= 300 else (0, 160, 255) if cnt >= 100 else (100, 100, 100)
        cv2.putText(frame, f"{lbl:>15s}: {cnt:4d}",
                    (8, y + i * 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)

    # Keys help
    cv2.putText(frame, "SPACE=record  Q=quit  1-6=label",
                (w - 310, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 80, 80), 1, cv2.LINE_AA)


# ── Main ──────────────────────────────────────────────────────────────────────

def run():
    DATA_DIR.mkdir(exist_ok=True)

    # Prepare CSV — write header only if file is new
    write_header = not DATA_FILE.exists()
    csv_file     = open(DATA_FILE, "a", newline="")
    writer       = csv.writer(csv_file)
    if write_header:
        writer.writerow(["label", "timestamp"] + FEATURE_COLS)
        print(f"Created {DATA_FILE}")
    else:
        print(f"Appending to {DATA_FILE}")

    cap    = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam.")

    engine    = PoseEngine(model_complexity=1)
    label     = "squat"
    recording = False
    counts    = get_existing_counts()
    frames_this_session = 0
    t_last    = time.time()
    fps       = 0.0

    print("\nData collector ready.")
    print("Keys: SPACE=toggle record  Q=quit  1-6=switch label")
    print("Target: 300+ frames per class\n")
    for k, v in LABELS.items():
        print(f"  {k} → {v}  ({counts[v]} frames so far)")

    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.flip(frame, 1)

        kp, angles, out = engine.process_frame(frame, draw_overlay=True)

        # FPS
        now  = time.time()
        fps  = 0.9 * fps + 0.1 * (1.0 / max(now - t_last, 1e-6))
        t_last = now

        if recording and kp is not None and angles is not None:
            features = extract_features(kp.landmarks, angles,
                                        frame.shape[1], frame.shape[0])
            writer.writerow([label, now] + features)
            counts[label]       += 1
            frames_this_session += 1

        draw_ui(out, label, recording, counts, fps)
        cv2.imshow("Data Collector", out)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord(" "):
            recording = not recording
            state = "STARTED" if recording else "STOPPED"
            print(f"Recording {state} for label '{label}' "
                  f"(total: {counts[label]} frames)")
        elif chr(key) in LABELS:
            label     = LABELS[chr(key)]
            recording = False
            print(f"Switched to label: {label}  ({counts[label]} frames)")

    csv_file.close()
    cap.release()
    engine.release()
    cv2.destroyAllWindows()

    print(f"\nSession complete. {frames_this_session} new frames saved.")
    print(f"File: {DATA_FILE}")
    print("\nFrame counts:")
    for lbl, cnt in counts.items():
        status = "✓ ready" if cnt >= 300 else f"need {300 - cnt} more"
        print(f"  {lbl:>15s}: {cnt:4d}  {status}")


if __name__ == "__main__":
    run()
