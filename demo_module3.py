"""
Module 3 — Live Demo
---------------------
Integrates:
  - PoseEngine       (Module 1)
  - RepCounter       (Module 2a)
  - ExerciseClassifier (Module 2b)
  - FormChecker      (Module 3a)  ← new
  - FatigueDetector  (Module 3b)  ← new

What you'll see:
  - Top bar: exercise, rep, set
  - Right panel: fatigue state badge + signal bars
  - Bottom overlay: form warning (yellow = warn, red = error)
  - Fatigue state changes colour of skeleton overlay

Run:
    python demo_module3.py

Keys:
    Q  — quit
    R  — reset all
    1–5 — force exercise (squat/push_up/curl/lunge/press)
"""

import cv2
import time
import numpy as np

from pose_engine          import PoseEngine, draw_status_bar
from rep_counter          import RepCounter
from exercise_classifier  import ExerciseClassifier
from form_rules           import FormChecker
from fatigue_detector     import FatigueDetector


# ─── Colours ──────────────────────────────────────────────────────────────────

STATE_COLORS = {
    "fresh":     (0, 220, 120),     # green
    "fatiguing": (0, 180, 255),     # amber-ish
    "unsafe":    (0, 60, 255),      # red
}

SEVERITY_COLORS = {
    "warn":  (0, 200, 255),
    "error": (0, 60, 255),
}


# ─── Draw helpers ─────────────────────────────────────────────────────────────

def draw_form_warning(frame, message: str, severity: str):
    """Draw form cue at the bottom of the frame."""
    if not message:
        return
    h, w = frame.shape[:2]
    color = SEVERITY_COLORS.get(severity, (200, 200, 200))

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - 52), (w, h), (10, 10, 10), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    cv2.putText(
        frame, message,
        (16, h - 18),
        cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2, cv2.LINE_AA,
    )


def draw_fatigue_panel(frame, report, x=None):
    """Draw fatigue state badge + 3 signal bars on the right side."""
    h, w = frame.shape[:2]
    if x is None:
        x = w - 170

    if report is None:
        return

    state  = report.state
    color  = STATE_COLORS.get(state, (200, 200, 200))

    # State badge
    badge_text = f"  {state.upper()}  "
    cv2.rectangle(frame, (x, 12), (w - 12, 48), (20, 20, 20), -1)
    cv2.putText(frame, badge_text, (x + 6, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)

    # Signal bars
    labels = [
        ("Speed",    report.speed_drop,      0.45, 1.0),
        ("ROM",      report.rom_drop,        0.30, 1.0),
        ("Stability",report.stability_ratio, 2.5,  4.0),
    ]

    for i, (label, val, warn_thresh, max_val) in enumerate(labels):
        by = 62 + i * 36
        cv2.putText(frame, label, (x, by + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 160, 160), 1, cv2.LINE_AA)

        bar_w = w - 12 - x - 60
        filled = int(min(1.0, (val or 0) / max_val) * bar_w) if val else 0
        bar_color = (0, 80, 200) if (val or 0) >= warn_thresh else (0, 180, 90)

        cv2.rectangle(frame, (x, by + 16), (x + bar_w, by + 28), (40, 40, 40), -1)
        if filled > 0:
            cv2.rectangle(frame, (x, by + 16), (x + filled, by + 28), bar_color, -1)

        pct = f"{int((val or 0) * 100)}%" if val is not None else "--"
        cv2.putText(frame, pct, (x + bar_w + 4, by + 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1, cv2.LINE_AA)


def draw_rep_arc(frame, reps, target, cx, cy, radius=50, color=(0, 220, 120)):
    fraction  = reps / max(target, 1)
    angle_deg = int(fraction * 360)
    cv2.circle(frame, (cx, cy), radius, (40, 40, 40), 6)
    if angle_deg > 0:
        cv2.ellipse(frame, (cx, cy), (radius, radius),
                    -90, 0, angle_deg, color, 6)
    cv2.putText(frame, str(reps), (cx - 14, cy + 8),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, f"/{target}", (cx - 12, cy + 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 160, 160), 1, cv2.LINE_AA)


# ─── Main loop ────────────────────────────────────────────────────────────────

def run():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam.")

    engine     = PoseEngine(model_complexity=1)
    classifier = ExerciseClassifier()
    checker    = FormChecker()
    fatigue    = FatigueDetector()

    exercise   = "squat"
    counter    = RepCounter(exercise)
    auto       = True
    prev_pos   = "up"

    flash_msg  = ""
    flash_end  = 0.0

    print("Module 3 demo — Q to quit, R to reset, 1-5 to force exercise")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        h, w  = frame.shape[:2]

        kp, angles, out = engine.process_frame(frame, draw_overlay=True)

        fatigue_report = fatigue.current_report
        state_color    = STATE_COLORS.get(
            fatigue_report.state if fatigue_report else "fresh",
            (0, 220, 120)
        )

        form_report = None

        if angles:
            # ── Auto-detect exercise ──
            if auto:
                detected = classifier.update(angles)
                if detected != "unknown" and detected != exercise:
                    exercise = detected
                    counter  = RepCounter(exercise)
                    checker  = FormChecker()
                    fatigue.reset()

            # ── Form check every frame ──
            form_report = checker.check(angles, exercise)

            # ── Rep counting + fatigue lifecycle ──
            cur_pos = counter.state.position
            angle   = counter.current_angle

            # Rep starting (going down)
            if cur_pos == "down" and prev_pos == "up":
                if angle is not None:
                    fatigue.begin_rep(angle)

            # Mid-rep: feed angle to fatigue
            if angle is not None:
                fatigue.update(angle)

            # Count the rep
            event = counter.update(angles)

            if event == "rep":
                # Rep done: update fatigue + form memory
                fatigue_report = fatigue.end_rep(counter.state.reps)
                fired = checker.on_rep_complete()

                flash_msg = f"Rep {counter.state.reps}"
                flash_end = time.time() + 0.5

                # Escalate flash if fatiguing/unsafe
                if fatigue_report and fatigue_report.state == "unsafe":
                    flash_msg = "STOP — rest now"
                    flash_end = time.time() + 2.5
                elif fatigue_report and fatigue_report.state == "fatiguing":
                    flash_msg = "Fatigue detected — slow down"
                    flash_end = time.time() + 1.5

            elif event == "set_done":
                flash_msg = f"Set {counter.state.sets} complete — rest!"
                flash_end = time.time() + 3.0
                fatigue.reset()
                checker.reset_set()

            elif event == "workout_done":
                flash_msg = "Workout done!"
                flash_end = time.time() + 4.0

            prev_pos = cur_pos

        # ── Draw UI ──────────────────────────────────────────────────────────

        # Status bar
        state_str  = fatigue_report.state.upper() if fatigue_report else "FRESH"
        state_msg  = fatigue_report.message        if fatigue_report else ""
        draw_status_bar(out, [
            f"{'[AUTO] ' if auto else ''}"
            f"{exercise.replace('_', ' ').upper()}  |  "
            f"Set {counter.state.sets + 1}/{counter.state.target_sets}  |  "
            f"Rep {counter.state.reps}/{counter.state.target_reps}  |  "
            f"{state_str}",
            state_msg,
        ], color=state_color)

        # Rep arc
        draw_rep_arc(out, counter.state.reps, counter.state.target_reps,
                     cx=w - 70, cy=h - 70, color=state_color)

        # Fatigue panel
        draw_fatigue_panel(out, fatigue_report)

        # Form warning (only while in bottom position — most useful)
        if form_report and form_report.worst_message:
            sev = form_report.violations[0].severity if form_report.violations else "warn"
            draw_form_warning(out, form_report.worst_message, sev)

        # Flash
        if time.time() < flash_end and flash_msg:
            fh, fw = out.shape[:2]
            overlay = out.copy()
            cv2.rectangle(overlay, (fw // 4, fh // 2 - 40),
                          (3 * fw // 4, fh // 2 + 40), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.7, out, 0.3, 0, out)
            cv2.putText(out, flash_msg,
                        (fw // 4 + 20, fh // 2 + 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, state_color, 2, cv2.LINE_AA)

        cv2.imshow("Module 3 — Form + Fatigue", out)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            counter = RepCounter(exercise)
            checker = FormChecker()
            fatigue.reset()
            prev_pos = "up"
        elif key == ord("a"):
            auto = not auto
            classifier.reset()
        elif key == ord("1"): exercise = "squat";          counter = RepCounter(exercise); checker = FormChecker(); fatigue.reset()
        elif key == ord("2"): exercise = "push_up";        counter = RepCounter(exercise); checker = FormChecker(); fatigue.reset()
        elif key == ord("3"): exercise = "bicep_curl";     counter = RepCounter(exercise); checker = FormChecker(); fatigue.reset()
        elif key == ord("4"): exercise = "lunge";          counter = RepCounter(exercise); checker = FormChecker(); fatigue.reset()
        elif key == ord("5"): exercise = "shoulder_press"; counter = RepCounter(exercise); checker = FormChecker(); fatigue.reset()

    cap.release()
    engine.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run()
