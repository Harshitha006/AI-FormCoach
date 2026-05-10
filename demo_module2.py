"""
Module 2 — Live Demo
---------------------
Ties together:
  - PoseEngine (Module 1)       → keypoints + joint angles
  - ExerciseClassifier (2b)     → auto-detects exercise
  - RepCounter (2a)             → counts reps + sets

Run:
    python demo_module2.py

Controls:
    Q   — quit
    R   — reset rep/set count
    1   — force exercise: squat
    2   — force exercise: push_up
    3   — force exercise: bicep_curl
    4   — force exercise: lunge
    5   — force exercise: shoulder_press
    A   — toggle auto-detect on/off
"""

import cv2
import time
from pose_engine import PoseEngine, draw_status_bar
from rep_counter import RepCounter, EXERCISE_CONFIG
from exercise_classifier import ExerciseClassifier


# ─── Overlay helpers ───────────────────────────────────────────────────────────

EXERCISE_COLORS = {
    "squat":          (0, 220, 120),
    "push_up":        (0, 160, 255),
    "bicep_curl":     (255, 180, 0),
    "lunge":          (180, 0, 255),
    "shoulder_press": (0, 230, 230),
    "unknown":        (160, 160, 160),
}

def draw_rep_arc(frame, reps, target_reps, cx, cy, radius=55):
    """Draw a circular progress arc for reps in the bottom-right corner."""
    import numpy as np
    fraction = reps / max(target_reps, 1)
    angle_deg = int(fraction * 360)

    # Background circle
    cv2.circle(frame, (cx, cy), radius, (40, 40, 40), 6)
    # Progress arc (OpenCV uses ellipse for arcs)
    if angle_deg > 0:
        cv2.ellipse(
            frame, (cx, cy), (radius, radius),
            -90, 0, angle_deg,
            (0, 220, 120), 6,
        )
    # Rep text in center
    cv2.putText(
        frame, str(reps),
        (cx - 14, cy + 8),
        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA,
    )
    cv2.putText(
        frame, f"/{target_reps}",
        (cx - 12, cy + 26),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA,
    )


def draw_angle_bar(frame, angle, exercise, h, w):
    """Draw a vertical bar on the left showing current joint angle depth."""
    if angle is None:
        return
    cfg = EXERCISE_CONFIG.get(exercise, {})
    lo = cfg.get("down_thresh", 60)
    hi = cfg.get("up_thresh", 170)

    bar_x, bar_y, bar_h, bar_w = 18, 80, h - 160, 14
    # Background
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                  (40, 40, 40), -1)
    # Fill level
    fraction = 1.0 - max(0, min(1, (angle - lo) / max(hi - lo, 1)))
    fill_h = int(fraction * bar_h)
    color = EXERCISE_COLORS.get(exercise, (0, 220, 120))
    cv2.rectangle(
        frame,
        (bar_x, bar_y + bar_h - fill_h),
        (bar_x + bar_w, bar_y + bar_h),
        color, -1,
    )
    # Angle label
    cv2.putText(
        frame, f"{int(angle)}°",
        (bar_x - 4, bar_y + bar_h + 18),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA,
    )


def draw_event_flash(frame, message, alpha=0.85):
    """Flash a big message in the center of the frame for 1 frame."""
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (w // 4, h // 2 - 40), (3 * w // 4, h // 2 + 40),
                  (0, 0, 0), -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    cv2.putText(
        frame, message,
        (w // 4 + 20, h // 2 + 12),
        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 160), 2, cv2.LINE_AA,
    )


# ─── Main demo loop ────────────────────────────────────────────────────────────

def run():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam.")

    engine     = PoseEngine(model_complexity=1)
    classifier = ExerciseClassifier()

    current_exercise = "squat"
    counter          = RepCounter(current_exercise)
    auto_detect      = True

    flash_message    = ""
    flash_until      = 0.0

    print("Module 2 demo running — press Q to quit.")
    print("Keys: 1=squat  2=push_up  3=curl  4=lunge  5=press  A=auto  R=reset")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        h, w  = frame.shape[:2]

        # ── Pose + angles ──
        kp, angles, out = engine.process_frame(frame, draw_overlay=True)

        # ── Classify + count ──
        if angles:
            if auto_detect:
                detected = classifier.update(angles)
                if detected != "unknown" and detected != current_exercise:
                    current_exercise = detected
                    counter = RepCounter(current_exercise)

            event = counter.update(angles)

            if event == "rep":
                flash_message = f"Rep {counter.state.reps}!"
                flash_until   = time.time() + 0.6
            elif event == "set_done":
                flash_message = f"Set {counter.state.sets} done — rest!"
                flash_until   = time.time() + 2.0
            elif event == "workout_done":
                flash_message = "Workout complete!"
                flash_until   = time.time() + 3.0

        # ── Draw UI ──
        state = counter.state
        color = EXERCISE_COLORS.get(current_exercise, (200, 200, 200))

        status_lines = [
            f"{'[AUTO] ' if auto_detect else ''}"
            f"{current_exercise.replace('_',' ').upper()}  |  "
            f"Set {state.sets + 1}/{state.target_sets}  |  "
            f"Rep {state.reps}/{state.target_reps}",
            f"Position: {state.position.upper()}  |  "
            f"Angle: {int(counter.current_angle):.0f}°"
            if counter.current_angle else "Position: —",
        ]
        draw_status_bar(out, status_lines, color=color)
        draw_rep_arc(out, state.reps, state.target_reps,
                     cx=w - 70, cy=h - 70)
        if angles:
            draw_angle_bar(out, counter.current_angle, current_exercise, h, w)

        # Flash event messages
        if time.time() < flash_until:
            draw_event_flash(out, flash_message)

        cv2.imshow("Module 2 — Rep Counter", out)

        # ── Key handling ──
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            counter = RepCounter(current_exercise)
            flash_message = "Reset!"
            flash_until   = time.time() + 0.8
        elif key == ord("a"):
            auto_detect = not auto_detect
            classifier.reset()
        elif key == ord("1"):
            current_exercise = "squat";          counter = RepCounter(current_exercise)
        elif key == ord("2"):
            current_exercise = "push_up";        counter = RepCounter(current_exercise)
        elif key == ord("3"):
            current_exercise = "bicep_curl";     counter = RepCounter(current_exercise)
        elif key == ord("4"):
            current_exercise = "lunge";          counter = RepCounter(current_exercise)
        elif key == ord("5"):
            current_exercise = "shoulder_press"; counter = RepCounter(current_exercise)

    cap.release()
    engine.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run()
