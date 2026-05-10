"""
demo_module4.py — Full Workout Runner (with error handling)
------------------------------------------------------------
Full pipeline:
  SafeCamera → SafePoseEngine → RepCounter → FormChecker
  → FatigueDetector → Coach → SafeDB

Recovers from:
  - Webcam drops / reconnects
  - MediaPipe crashes on bad frames
  - DB write failures (workout continues even if DB is down)
  - Ctrl+C / unexpected crashes (session always saved on exit)
  - Invalid exercise name
  - Out-of-range angle values

Run:
    python demo_module4.py

Keys:
    Q     — quit + save session
    SPACE — skip rest timer / dismiss drill card
    R     — reset current set
    A     — toggle auto-detect
    1–5   — force exercise
"""

import cv2
import time

from error_handling      import (
    SafeCamera, SafePoseEngine, SafeDB,
    graceful_shutdown, setup_logging,
    validate_angle, validate_exercise,
    CameraError,
)
from rep_counter         import RepCounter
from exercise_classifier import ExerciseClassifier
from form_rules          import FormChecker, FORM_RULES
from fatigue_detector    import FatigueDetector
from coach               import Coach, CORRECTIVE_DRILLS
from pose_engine         import draw_status_bar

log = setup_logging()


# ─── Colors ───────────────────────────────────────────────────────────────────

STATE_COLORS = {
    "fresh":     (0, 220, 120),
    "fatiguing": (0, 180, 255),
    "unsafe":    (0, 60, 255),
}
ACTION_COLORS = {
    "continue":         (0, 220, 120),
    "reduce_reps":      (0, 180, 255),
    "force_rest":       (0, 140, 255),
    "stop_set":         (0, 60, 255),
    "corrective_drill": (200, 160, 0),
}


# ─── UI helpers ───────────────────────────────────────────────────────────────

def draw_coach_banner(frame, action, message):
    if not action or action == "continue":
        return
    w     = frame.shape[1]
    color = ACTION_COLORS.get(action, (200, 200, 200))
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 52), (w, 84), (10, 10, 10), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
    cv2.putText(frame, f"COACH: {message}", (14, 74),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)


def draw_form_warning(frame, message, severity):
    if not message:
        return
    h, w  = frame.shape[:2]
    color = (0, 60, 255) if severity == "error" else (0, 200, 255)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - 52), (w, h), (10, 10, 10), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
    cv2.putText(frame, message, (16, h - 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)


def draw_rest_timer(frame, seconds_remaining, reason="Rest"):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, h), (10, 10, 10), -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)
    cv2.putText(frame, reason, (w // 2 - 120, h // 2 - 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 200, 200), 2, cv2.LINE_AA)
    cv2.putText(frame, str(max(0, int(seconds_remaining))),
                (w // 2 - 40, h // 2 + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 3.5, (0, 220, 120), 4, cv2.LINE_AA)
    cv2.putText(frame, "Press SPACE to skip", (w // 2 - 110, h // 2 + 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (140, 140, 140), 1, cv2.LINE_AA)


def draw_drill_screen(frame, drill_id):
    h, w    = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, h), (10, 10, 10), -1)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
    info = CORRECTIVE_DRILLS.get(drill_id, {})
    cv2.putText(frame, "Corrective drill", (40, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 160, 0), 2, cv2.LINE_AA)
    cv2.putText(frame, info.get("name", drill_id), (40, 140),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
    words = info.get("desc", "").split()
    lines, cur = [], ""
    for word in words:
        if len(cur) + len(word) + 1 > 52:
            lines.append(cur); cur = word
        else:
            cur = (cur + " " + word).strip()
    if cur:
        lines.append(cur)
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (40, 195 + i * 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1, cv2.LINE_AA)
    cv2.putText(frame, "Press SPACE to continue", (40, h - 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (140, 140, 140), 1, cv2.LINE_AA)


def draw_rep_arc(frame, reps, target, cx, cy, color=(0, 220, 120)):
    frac = reps / max(target, 1)
    cv2.circle(frame, (cx, cy), 50, (40, 40, 40), 6)
    if frac > 0:
        cv2.ellipse(frame, (cx, cy), (50, 50), -90, 0, int(frac * 360), color, 6)
    cv2.putText(frame, str(reps), (cx - 14, cy + 8),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, f"/{target}", (cx - 12, cy + 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 160, 160), 1, cv2.LINE_AA)


def draw_no_db_warning(frame):
    """Subtle corner badge when DB is unavailable."""
    cv2.putText(frame, "DB offline", (10, frame.shape[0] - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (80, 80, 200), 1, cv2.LINE_AA)


def switch_exercise(name: str, checker, fatigue, coach) -> tuple:
    """Safely switch to a new exercise. Returns (exercise, counter, checker, fatigue)."""
    try:
        exercise = validate_exercise(name)
    except Exception as e:
        log.warning(str(e))
        return name, None, checker, fatigue

    counter = RepCounter(exercise)
    checker = FormChecker()
    fatigue.reset()
    coach.reset_session()
    log.info(f"Switched to exercise: {exercise}")
    return exercise, counter, checker, fatigue


# ─── Main loop ────────────────────────────────────────────────────────────────

def run():
    log.info("Starting workout session")

    # ── Initialise all components ──────────────────────────────────────────
    try:
        cam = SafeCamera(index=0)
    except CameraError as e:
        print(f"\nError: {e}")
        print("Make sure your webcam is connected and not in use by another app.")
        return

    engine     = SafePoseEngine(model_complexity=1)
    classifier = ExerciseClassifier()
    checker    = FormChecker()
    fatigue    = FatigueDetector()
    coach      = Coach()
    db         = SafeDB()

    # Load past mistake memory so coach remembers previous sessions
    past_mistakes = db.load_mistake_memory()
    for row in past_mistakes:
        from coach import MistakeRecord
        key = f"{row['exercise']}:{row['rule_id']}"
        coach.mistake_memory[key] = MistakeRecord(
            exercise=row["exercise"],
            rule_id=row["rule_id"],
            message=row["message"],
            count=row["count"],
            total_reps=row["total_reps"],
        )
    if past_mistakes:
        log.info(f"Loaded {len(past_mistakes)} mistake memory records")

    exercise   = "squat"
    counter    = RepCounter(exercise)
    auto       = True
    prev_pos   = "up"
    set_number = 1

    session_id = db.start_session([exercise])
    set_id     = db.start_set(session_id, set_number, exercise)

    last_action = "continue"
    last_msg    = ""
    last_fat    = None
    rest_until  = 0.0
    rest_reason = "Rest"
    drill_id    = None
    show_drill  = False
    flash_msg   = ""
    flash_end   = 0.0

    print("Workout running — Q to quit, SPACE skip rest/drill, 1-5 exercise, A auto-detect")

    # ── Graceful shutdown wraps the entire loop ───────────────────────────
    with graceful_shutdown(camera=cam, engine=engine, db=db, session_id=session_id):

        while True:
            # ── Read frame ────────────────────────────────────────────────
            frame = cam.read()
            if frame is None:
                # Dropped frame — skip, camera already logged it
                continue

            frame = cv2.flip(frame, 1)
            h, w  = frame.shape[:2]
            now   = time.time()

            # ── Rest timer screen ──────────────────────────────────────────
            if now < rest_until:
                _, _, out = engine.process_frame(frame, draw_overlay=False)
                if out is None:
                    out = frame.copy()
                draw_rest_timer(out, rest_until - now, rest_reason)
                if not db.is_available:
                    draw_no_db_warning(out)
                cv2.imshow("AI Fitness Trainer", out)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord(" "):
                    rest_until = 0
                continue

            # ── Drill card screen ──────────────────────────────────────────
            if show_drill and drill_id:
                _, _, out = engine.process_frame(frame, draw_overlay=False)
                if out is None:
                    out = frame.copy()
                draw_drill_screen(out, drill_id)
                cv2.imshow("AI Fitness Trainer", out)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord(" "):
                    show_drill = False
                    drill_id   = None
                continue

            # ── Pose estimation ───────────────────────────────────────────
            kp, angles, out = engine.process_frame(frame, draw_overlay=True)
            if out is None:
                out = frame.copy()

            form_report = None
            state_color = STATE_COLORS.get(
                last_fat.state if last_fat else "fresh", (0, 220, 120)
            )

            # ── Exercise logic (only when pose is valid) ───────────────────
            if angles is not None:

                # Auto-detect exercise
                if auto:
                    try:
                        detected = classifier.update(angles)
                        if detected != "unknown" and detected != exercise:
                            exercise, counter, checker, fatigue = switch_exercise(
                                detected, checker, fatigue, coach
                            )
                            set_id = db.start_set(session_id, set_number, exercise)
                    except Exception as e:
                        log.warning(f"Classifier error: {e}")

                # Form check
                try:
                    form_report = checker.check(angles, exercise)
                except Exception as e:
                    log.warning(f"FormChecker error: {e}")

                # Rep counting with validated angles
                try:
                    cur_pos = counter.state.position
                    angle   = validate_angle(counter.current_angle, "rep-tracking")

                    if cur_pos == "down" and prev_pos == "up" and angle is not None:
                        fatigue.begin_rep(angle)
                    if angle is not None:
                        fatigue.update(angle)

                    event = counter.update(angles)
                except Exception as e:
                    log.warning(f"RepCounter error: {e}")
                    event   = None
                    cur_pos = prev_pos

                # ── Handle rep event ───────────────────────────────────────
                if event == "rep":
                    rep_num = counter.state.reps

                    try:
                        fat_report = fatigue.end_rep(rep_num)
                        last_fat   = fat_report
                    except Exception as e:
                        log.warning(f"FatigueDetector error: {e}")
                        fat_report = None

                    fired = []
                    try:
                        fired = checker.on_rep_complete()
                    except Exception as e:
                        log.warning(f"FormChecker.on_rep_complete error: {e}")

                    # DB logging — failures are swallowed by SafeDB
                    if fat_report:
                        db.log_fatigue_event(
                            set_id, rep_num,
                            state=fat_report.state,
                            speed_drop=fat_report.speed_drop,
                            rom_drop=fat_report.rom_drop,
                            stability_ratio=fat_report.stability_ratio,
                            signals=fat_report.signals_fired,
                        )
                    for rule_id in fired:
                        sev = next(
                            (r["severity"] for r in FORM_RULES.get(exercise, [])
                             if r["rule_id"] == rule_id), "warn",
                        )
                        db.log_form_event(set_id, rep_num, rule_id=rule_id, severity=sev)

                    # Coach decision
                    try:
                        ca          = coach.on_rep(fat_report, fired, counter.state, exercise)
                        last_action = ca.action
                        last_msg    = ca.message

                        if ca.action != "continue":
                            db.log_coach_action(session_id, exercise, rep_num,
                                                ca.action, ca.message)
                        if ca.new_rep_target:
                            counter.override_target(ca.new_rep_target)
                        if ca.action == "stop_set":
                            db.end_set(set_id, counter.state.reps,
                                       fatigue_state=fat_report.state if fat_report else "fresh")
                            rest_until  = now + (ca.rest_seconds or 90)
                            rest_reason = "Rest — form breakdown"
                            set_number += 1
                            counter.reset_set()
                            fatigue.reset()
                            checker.reset_set()
                            set_id = db.start_set(session_id, set_number, exercise)
                    except Exception as e:
                        log.warning(f"Coach error: {e}")

                    flash_msg = f"Rep {rep_num}"
                    flash_end = now + 0.5
                    log.debug(f"Rep {rep_num} | exercise={exercise} | "
                              f"fatigue={fat_report.state if fat_report else 'n/a'} | "
                              f"form_errors={fired}")

                elif event == "set_done":
                    try:
                        db.end_set(set_id, counter.state.reps,
                                   fatigue_state=last_fat.state if last_fat else "fresh")
                        db.save_mistake_memory(coach.mistake_summary())

                        sa          = coach.on_set_complete(exercise)
                        last_action = sa.action
                        last_msg    = sa.message

                        rest_secs   = 60 + (sa.rest_seconds or 0)
                        rest_until  = now + rest_secs
                        rest_reason = f"Set {set_number} done — rest {rest_secs}s"

                        if sa.drill:
                            drill_id   = sa.drill
                            show_drill = True

                        set_number += 1
                        counter.reset_set()
                        fatigue.reset()
                        checker.reset_set()
                        set_id = db.start_set(session_id, set_number, exercise)
                        log.info(f"Set {set_number - 1} complete for {exercise}")
                    except Exception as e:
                        log.error(f"Set-complete handling error: {e}")

                    flash_msg = "Set done!"
                    flash_end = now + 0.8

                prev_pos = cur_pos if angles is not None else prev_pos

            # ── Draw UI ───────────────────────────────────────────────────
            state_str = last_fat.state.upper() if last_fat else "FRESH"
            draw_status_bar(out, [
                f"{'[AUTO] ' if auto else ''}"
                f"{exercise.replace('_', ' ').upper()}  |  "
                f"Set {set_number}  |  "
                f"Rep {counter.state.reps}/{counter.state.target_reps}  |  "
                f"{state_str}",
                last_fat.message if last_fat else "Warming up…",
            ], color=state_color)

            draw_coach_banner(out, last_action, last_msg)
            draw_rep_arc(out, counter.state.reps, counter.state.target_reps,
                         cx=w - 70, cy=h - 70, color=state_color)

            if form_report and form_report.worst_message:
                sev = form_report.violations[0].severity if form_report.violations else "warn"
                draw_form_warning(out, form_report.worst_message, sev)

            if not db.is_available:
                draw_no_db_warning(out)

            if now < flash_end:
                ov = out.copy()
                cv2.rectangle(ov, (w // 4, h // 2 - 40),
                              (3 * w // 4, h // 2 + 40), (0, 0, 0), -1)
                cv2.addWeighted(ov, 0.7, out, 0.3, 0, out)
                cv2.putText(out, flash_msg, (w // 4 + 20, h // 2 + 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, state_color, 2, cv2.LINE_AA)

            cv2.imshow("AI Fitness Trainer", out)

            # ── Key handling ──────────────────────────────────────────────
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord(" "):
                rest_until = 0
                show_drill = False
            elif key == ord("r"):
                counter = RepCounter(exercise)
                checker = FormChecker()
                fatigue.reset()
            elif key == ord("a"):
                auto = not auto
                classifier.reset()
            elif key == ord("1"):
                exercise, counter, checker, fatigue = switch_exercise(
                    "squat", checker, fatigue, coach)
            elif key == ord("2"):
                exercise, counter, checker, fatigue = switch_exercise(
                    "push_up", checker, fatigue, coach)
            elif key == ord("3"):
                exercise, counter, checker, fatigue = switch_exercise(
                    "bicep_curl", checker, fatigue, coach)
            elif key == ord("4"):
                exercise, counter, checker, fatigue = switch_exercise(
                    "lunge", checker, fatigue, coach)
            elif key == ord("5"):
                exercise, counter, checker, fatigue = switch_exercise(
                    "shoulder_press", checker, fatigue, coach)

    # ── Post-session summary (terminal) ────────────────────────────────────
    print("\n── Session summary ──────────────────────────────")
    for row in db.recent_sessions(limit=1):
        print(f"  Sets: {row['total_sets']}  "
              f"Reps: {row['total_reps']}  "
              f"Avg form: {round((row['avg_form_score'] or 0) * 100, 1)}%")

    mistakes = coach.mistake_summary()
    if mistakes:
        print("\n── Top form mistakes ─────────────────────────────")
        for m in sorted(mistakes, key=lambda x: x["rate_pct"], reverse=True)[:5]:
            flag = " ← RECURRING" if m["recurring"] else ""
            print(f"  [{m['exercise']}] {m['message'][:55]}  "
                  f"{m['rate_pct']}%{flag}")

    for d in coach.session_start_drills():
        print(f"\n  Next session drill: {d['name']} — {d['desc']}")

    print(f"\nFull logs saved to: logs/fitness_trainer.log")


if __name__ == "__main__":
    run()
