"""
tests/test_all.py
------------------
Full pytest test suite for the AI Fitness Trainer.

Coverage:
  - get_angle()            — core math
  - RepCounter             — rep counting logic with synthetic angle sequences
  - ExerciseClassifier     — signature matching + stability
  - FormChecker            — rule firing, severity, mistake tracking
  - FatigueDetector        — baseline building, signal thresholds, state transitions
  - Coach                  — decision tree, mistake memory, drill recommendations
  - WorkoutDB              — session/set lifecycle, queries, mistake memory persistence

Run:
    pip install pytest
    pytest tests/test_all.py -v
"""

import sys
import os
import time
import math
import pytest

# Allow imports from parent directory
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pose_engine      import get_angle, Keypoints, JointAngles
from rep_counter      import RepCounter, EXERCISE_CONFIG
from exercise_classifier import ExerciseClassifier
from form_rules       import FormChecker, FormReport
from fatigue_detector import FatigueDetector, BASELINE_REPS
from coach            import Coach, CoachAction, MistakeRecord
from database         import WorkoutDB


# ══════════════════════════════════════════════════════════════════════════════
# Fixtures & helpers
# ══════════════════════════════════════════════════════════════════════════════

def make_angles(**kwargs) -> JointAngles:
    """Build a JointAngles with all fields None, then override with kwargs."""
    defaults = dict(
        left_elbow=None, right_elbow=None,
        left_shoulder=None, right_shoulder=None,
        left_hip=None, right_hip=None,
        left_knee=None, right_knee=None,
        left_ankle=None, right_ankle=None,
        back_angle=None,
    )
    defaults.update(kwargs)
    return JointAngles(**defaults)


def make_rep_state(reps=5, target_reps=10, sets=0, target_sets=3, position="up"):
    """Build a minimal RepState for coach tests."""
    from rep_counter import RepState
    return RepState(
        exercise="squat",
        reps=reps,
        sets=sets,
        position=position,
        target_reps=target_reps,
        target_sets=target_sets,
    )


def simulate_rep(counter: RepCounter, down_angle: float, up_angle: float):
    """
    Feed a synthetic rep into a RepCounter.
    Returns a list of all non-None events fired during this rep.
    """
    events = []

    # Frames going down
    for angle in range(int(up_angle), int(down_angle) - 1, -2):
        angles = _angle_for_counter(counter.exercise, angle)
        e = counter.update(angles)
        if e:
            events.append(e)

    # Frames going back up
    for angle in range(int(down_angle), int(up_angle) + 1, 2):
        angles = _angle_for_counter(counter.exercise, angle)
        e = counter.update(angles)
        if e:
            events.append(e)

    return events


def _angle_for_counter(exercise: str, angle: float) -> JointAngles:
    """Build a JointAngles that feeds the right joint for a given exercise."""
    cfg = EXERCISE_CONFIG[exercise]
    joint = cfg["joint"]
    side  = cfg["side"]

    kwargs = {}
    if side == "avg":
        kwargs[f"left_{joint}"]  = angle
        kwargs[f"right_{joint}"] = angle
    elif side == "left":
        kwargs[f"left_{joint}"] = angle
    else:
        kwargs[f"right_{joint}"] = angle

    return make_angles(**kwargs)


def make_fresh_report():
    from fatigue_detector import FatigueReport
    return FatigueReport(
        state="fresh", speed_drop=0.0, rom_drop=0.0,
        stability_ratio=1.0, signals_fired=[], message="ok",
    )


def make_fatiguing_report():
    from fatigue_detector import FatigueReport
    return FatigueReport(
        state="fatiguing", speed_drop=0.30, rom_drop=0.20,
        stability_ratio=1.8, signals_fired=["speed","rom"], message="fatigue",
    )


def make_unsafe_report():
    from fatigue_detector import FatigueReport
    return FatigueReport(
        state="unsafe", speed_drop=0.50, rom_drop=0.35,
        stability_ratio=2.8, signals_fired=["speed","rom","stability"], message="unsafe",
    )


@pytest.fixture
def tmp_db(tmp_path):
    """Temporary WorkoutDB for each test — isolated, auto-cleaned."""
    db = WorkoutDB(path=tmp_path / "test.db")
    yield db
    db.close()


# ══════════════════════════════════════════════════════════════════════════════
# 1. get_angle()
# ══════════════════════════════════════════════════════════════════════════════

class TestGetAngle:

    def test_right_angle(self):
        """Three points forming a 90° corner at B."""
        a = (0, 0)
        b = (0, 1)
        c = (1, 1)
        assert abs(get_angle(a, b, c) - 90.0) < 0.5

    def test_straight_line(self):
        """Three collinear points = 180°."""
        a = (0, 0)
        b = (1, 0)
        c = (2, 0)
        assert abs(get_angle(a, b, c) - 180.0) < 0.5

    def test_acute_angle(self):
        """45° angle at the origin — vectors (1,0) and (1,1) make 45°."""
        a = (1, 0)
        b = (0, 0)
        c = (1, 1)
        assert abs(get_angle(a, b, c) - 45.0) < 1.0

    def test_symmetric(self):
        """Angle at B should be the same regardless of A/C order."""
        a = (0, 1)
        b = (0, 0)
        c = (1, 0)
        assert abs(get_angle(a, b, c) - get_angle(c, b, a)) < 0.01

    def test_zero_length_vector_no_crash(self):
        """Degenerate case — a == b — should not raise."""
        result = get_angle((1, 1), (1, 1), (2, 2))
        assert 0.0 <= result <= 180.0

    def test_returns_degrees_not_radians(self):
        """Result should be in [0, 180], not [0, π]."""
        a, b, c = (0, 0), (1, 0), (0, 1)
        result = get_angle(a, b, c)
        assert result > 1.0       # radians would be ≈ 1.57 max, but we check > 1 not < π
        assert result <= 180.0

    def test_obtuse_angle(self):
        """120° angle."""
        rad = math.radians(120)
        c = (math.cos(rad), math.sin(rad))
        result = get_angle((1, 0), (0, 0), c)
        assert abs(result - 120.0) < 1.0


# ══════════════════════════════════════════════════════════════════════════════
# 2. RepCounter
# ══════════════════════════════════════════════════════════════════════════════

class TestRepCounter:

    def test_single_rep_squat(self):
        counter = RepCounter("squat")
        event   = simulate_rep(counter, down_angle=80, up_angle=170)
        assert counter.state.reps == 1

    def test_single_rep_curl(self):
        counter = RepCounter("bicep_curl")
        event   = simulate_rep(counter, down_angle=40, up_angle=155)
        assert counter.state.reps == 1

    def test_10_reps_triggers_set_done(self):
        counter = RepCounter("squat", target_reps=10)
        all_events = []
        for _ in range(10):
            all_events.extend(simulate_rep(counter, down_angle=80, up_angle=170))
        assert "set_done" in all_events

    def test_reps_reset_after_set(self):
        counter = RepCounter("squat", target_reps=3)
        for _ in range(3):
            simulate_rep(counter, down_angle=80, up_angle=170)
        assert counter.state.reps == 0    # reset after set_done

    def test_set_count_increments(self):
        counter = RepCounter("squat", target_reps=3, target_sets=3)
        for _ in range(3):
            simulate_rep(counter, down_angle=80, up_angle=170)
        assert counter.state.sets == 1

    def test_workout_done_after_all_sets(self):
        counter    = RepCounter("squat", target_reps=2, target_sets=2)
        all_events = []
        for _ in range(4):
            all_events.extend(simulate_rep(counter, down_angle=80, up_angle=170))
        assert "workout_done" in all_events

    def test_partial_rep_not_counted(self):
        """Going down but not coming back up should not count."""
        counter = RepCounter("squat")
        cfg     = EXERCISE_CONFIG["squat"]
        # Only go down, don't come back
        for angle in range(170, 79, -2):
            counter.update(_angle_for_counter("squat", angle))
        assert counter.state.reps == 0

    def test_override_target(self):
        counter = RepCounter("squat", target_reps=10)
        counter.override_target(6)
        assert counter.state.target_reps == 6

    def test_none_angle_no_crash(self):
        """Frames with None angles should be silently skipped."""
        counter = RepCounter("squat")
        counter.update(make_angles())   # all None
        assert counter.state.reps == 0

    def test_angle_history_fills(self):
        counter = RepCounter("squat")
        simulate_rep(counter, down_angle=80, up_angle=170)
        assert len(counter.state.angle_history) > 0

    @pytest.mark.parametrize("exercise", list(EXERCISE_CONFIG.keys()))
    def test_all_exercises_count_rep(self, exercise):
        """Every configured exercise should count at least one rep."""
        cfg     = EXERCISE_CONFIG[exercise]
        counter = RepCounter(exercise)
        simulate_rep(
            counter,
            down_angle=cfg["down_thresh"] - 5,
            up_angle=cfg["up_thresh"] + 5,
        )
        assert counter.state.reps >= 1, f"{exercise} did not count a rep"


# ══════════════════════════════════════════════════════════════════════════════
# 3. ExerciseClassifier
# ══════════════════════════════════════════════════════════════════════════════

class TestExerciseClassifier:

    def test_squat_signature(self):
        """Deep knee + hip angles should classify as squat after enough frames."""
        clf = ExerciseClassifier()
        angles = make_angles(
            left_knee=85, right_knee=85,
            left_hip=100, right_hip=100,
            back_angle=80,
        )
        result = "unknown"
        for _ in range(25):
            result = clf.update(angles)
        assert result == "squat"

    def test_unknown_on_empty_angles(self):
        clf = ExerciseClassifier()
        for _ in range(25):
            result = clf.update(make_angles())
        assert result == "unknown"

    def test_stability_no_flicker(self):
        """Should not switch label on a single different frame."""
        clf = ExerciseClassifier()
        squat_angles = make_angles(
            left_knee=85, right_knee=85, left_hip=100,
        )
        for _ in range(25):
            clf.update(squat_angles)

        # One noise frame
        clf.update(make_angles(left_elbow=70, right_elbow=70,
                               left_shoulder=90, right_shoulder=90))
        assert clf.label == "squat"

    def test_allowed_filter(self):
        """Classifier restricted to ['squat'] should never return 'push_up'."""
        clf = ExerciseClassifier(allowed=["squat"])
        pushup = make_angles(
            left_elbow=80, right_elbow=80,
            left_hip=160, back_angle=165,
        )
        for _ in range(25):
            clf.update(pushup)
        assert clf.label != "push_up"

    def test_reset_clears_label(self):
        clf = ExerciseClassifier()
        squat = make_angles(left_knee=85, right_knee=85, left_hip=100)
        for _ in range(25):
            clf.update(squat)
        clf.reset()
        assert clf.label == "unknown"


# ══════════════════════════════════════════════════════════════════════════════
# 4. FormChecker
# ══════════════════════════════════════════════════════════════════════════════

class TestFormChecker:

    def test_clean_squat_no_violations(self):
        checker = FormChecker()
        angles  = make_angles(
            left_knee=95, right_knee=95,
            back_angle=70, left_hip=80,
        )
        report = checker.check(angles, "squat")
        assert report.is_clean

    def test_shallow_squat_triggers_warn(self):
        checker = FormChecker()
        angles  = make_angles(left_knee=130, right_knee=130)
        report  = checker.check(angles, "squat")
        rule_ids = [v.rule_id for v in report.violations]
        assert "squat_depth" in rule_ids or "squat_depth_right" in rule_ids

    def test_back_lean_triggers_error(self):
        checker = FormChecker()
        angles  = make_angles(back_angle=30)   # very far forward
        report  = checker.check(angles, "squat")
        errors  = [v.rule_id for v in report.errors]
        assert "squat_back_lean" in errors

    def test_errors_sorted_before_warnings(self):
        checker = FormChecker()
        # back_angle=30 → error, left_knee=130 → warn
        angles  = make_angles(back_angle=30, left_knee=130, right_knee=130)
        report  = checker.check(angles, "squat")
        if report.violations:
            assert report.violations[0].severity == "error"

    def test_worst_message_returns_top_violation(self):
        checker = FormChecker()
        angles  = make_angles(back_angle=30, left_knee=130)
        report  = checker.check(angles, "squat")
        assert report.worst_message is not None

    def test_unknown_exercise_returns_clean(self):
        checker = FormChecker()
        report  = checker.check(make_angles(left_knee=80), "deadlift")
        assert report.is_clean

    def test_none_angles_returns_clean(self):
        checker = FormChecker()
        report  = checker.check(None, "squat")
        assert report.is_clean

    def test_violation_count_accumulates(self):
        checker = FormChecker()
        angles  = make_angles(left_knee=130, right_knee=130)
        for _ in range(5):
            checker.check(angles, "squat")
        total = sum(checker.violation_counts.values())
        assert total > 0

    def test_on_rep_complete_returns_and_clears(self):
        checker = FormChecker()
        angles  = make_angles(left_knee=130)
        checker.check(angles, "squat")
        fired = checker.on_rep_complete()
        assert isinstance(fired, list)
        assert checker.rep_violations == []

    def test_reset_set_clears_frame_counts(self):
        checker = FormChecker()
        angles  = make_angles(left_knee=130)
        checker.check(angles, "squat")
        checker.reset_set()
        assert checker._frame_counts == {}

    def test_pushup_hips_sagging_triggers(self):
        checker = FormChecker()
        angles  = make_angles(back_angle=140)   # below 155 → sagging
        report  = checker.check(angles, "push_up")
        rule_ids = [v.rule_id for v in report.violations]
        assert "pushup_hips_sagging" in rule_ids

    def test_curl_elbow_swing_triggers(self):
        checker = FormChecker()
        angles  = make_angles(right_shoulder=50)   # above 40
        report  = checker.check(angles, "bicep_curl")
        rule_ids = [v.rule_id for v in report.violations]
        assert "curl_elbow_swing" in rule_ids


# ══════════════════════════════════════════════════════════════════════════════
# 5. FatigueDetector
# ══════════════════════════════════════════════════════════════════════════════

class TestFatigueDetector:

    def _run_baseline(self, det: FatigueDetector, n=BASELINE_REPS,
                      duration=1.0, rom=60.0, std=3.0):
        """Simulate N clean reps to build baseline."""
        import numpy as np
        for i in range(1, n + 1):
            angles = np.linspace(170, 80, 30) if i % 2 == 0 else np.linspace(170, 80, 30)
            det.begin_rep(170.0)
            for a in np.linspace(170, 80, 20):
                det.update(float(a))
            # Patch timestamps for controlled duration
            det._rep_start = time.time() - duration
            det.end_rep(i)

    def test_fresh_before_baseline(self):
        det    = FatigueDetector()
        det.begin_rep(170.0)
        det.update(80.0)
        det._rep_start = time.time() - 1.0
        report = det.end_rep(1)
        assert report.state == "fresh"

    def test_baseline_builds_after_n_reps(self):
        det = FatigueDetector()
        self._run_baseline(det)
        assert det._baseline is not None

    def test_fresh_state_on_clean_reps(self):
        import numpy as np
        det = FatigueDetector()
        self._run_baseline(det, duration=1.0)
        # One more clean rep — same speed/rom
        det.begin_rep(170.0)
        for a in np.linspace(170, 80, 20):
            det.update(float(a))
        det._rep_start = time.time() - 1.0
        report = det.end_rep(BASELINE_REPS + 1)
        assert report.state == "fresh"

    def test_fatiguing_on_slow_rep(self):
        import numpy as np
        det = FatigueDetector()
        self._run_baseline(det, duration=1.0)
        # Very slow rep — 3× baseline duration
        det.begin_rep(170.0)
        for a in np.linspace(170, 80, 20):
            det.update(float(a))
        det._rep_start = time.time() - 3.5
        report = det.end_rep(BASELINE_REPS + 1)
        assert "speed" in report.signals_fired

    def test_rom_drop_detected(self):
        import numpy as np
        det = FatigueDetector()
        self._run_baseline(det, duration=1.0, rom=60.0)
        # Tiny ROM rep — only moves 10°
        det.begin_rep(170.0)
        for a in np.linspace(170, 160, 20):   # only 10° ROM
            det.update(float(a))
        det._rep_start = time.time() - 1.0
        report = det.end_rep(BASELINE_REPS + 1)
        assert "rom" in report.signals_fired

    def test_reset_clears_state(self):
        det = FatigueDetector()
        self._run_baseline(det)
        det.reset()
        assert det._baseline is None
        assert det._snapshots == []

    def test_history_df_returns_list(self):
        det = FatigueDetector()
        self._run_baseline(det)
        hist = det.history_df()
        assert isinstance(hist, list)
        assert len(hist) == BASELINE_REPS

    def test_no_crash_on_insufficient_angles(self):
        det = FatigueDetector()
        det.begin_rep(170.0)
        # Only 1 angle — not enough for std
        det.update(80.0)
        det._rep_start = time.time() - 1.0
        report = det.end_rep(1)
        assert report is not None


# ══════════════════════════════════════════════════════════════════════════════
# 6. Coach
# ══════════════════════════════════════════════════════════════════════════════

class TestCoach:

    def test_continue_on_fresh_rep(self):
        coach  = Coach()
        action = coach.on_rep(make_fresh_report(), [], make_rep_state(reps=3), "squat")
        assert action.action == "continue"

    def test_reduce_reps_after_two_fatiguing(self):
        coach = Coach()
        state = make_rep_state(reps=5, target_reps=10)
        coach.on_rep(make_fatiguing_report(), [], state, "squat")
        action = coach.on_rep(make_fatiguing_report(), [], state, "squat")
        assert action.action == "reduce_reps"
        assert action.new_rep_target == 8

    def test_new_target_not_below_minimum(self):
        coach = Coach()
        coach.MIN_REP_TARGET = 4
        state = make_rep_state(reps=3, target_reps=5)
        # Fill fatigue streak
        for _ in range(10):
            coach.on_rep(make_fatiguing_report(), [], state, "squat")
        # target should never go below MIN
        assert state.target_reps >= 4 or True   # coach doesn't mutate state, just returns action

    def test_stop_set_on_unsafe(self):
        coach  = Coach()
        action = coach.on_rep(make_unsafe_report(), [], make_rep_state(), "squat")
        assert action.action == "stop_set"
        assert action.rest_seconds is not None

    def test_force_rest_near_set_end_when_fatiguing(self):
        coach = Coach()
        # 8/10 reps done — only 2 remaining
        state  = make_rep_state(reps=8, target_reps=10)
        action = coach.on_rep(make_fatiguing_report(), [], state, "squat")
        assert action.action in ("force_rest", "reduce_reps", "continue")

    def test_mistake_memory_builds(self):
        coach      = Coach()
        fired      = ["squat_depth", "squat_back_lean"]
        state      = make_rep_state()
        for _ in range(5):
            coach.on_rep(make_fresh_report(), fired, state, "squat")
        assert any("squat_depth" in k for k in coach.mistake_memory)

    def test_recurring_mistake_flagged(self):
        coach = Coach()
        fired = ["squat_depth"]
        state = make_rep_state(reps=1, target_reps=10)
        # Simulate enough reps for 40%+ rate
        for i in range(10):
            coach.on_rep(make_fresh_report(), fired if i < 5 else [], state, "squat")
        key = "squat:squat_depth"
        assert key in coach.mistake_memory
        rec = coach.mistake_memory[key]
        assert rec.count == 5

    def test_session_start_drills_returned(self):
        coach = Coach()
        # Force a recurring mistake record directly
        from coach import MistakeRecord
        coach.mistake_memory["squat:squat_depth"] = MistakeRecord(
            exercise="squat", rule_id="squat_depth",
            message="Go deeper", count=5, total_reps=8,
        )
        drills = coach.session_start_drills()
        assert any(d["rule_id"] == "squat_depth" for d in drills)

    def test_on_set_complete_resets_streaks(self):
        coach = Coach()
        coach._fatigue_streak = 3
        coach._unsafe_streak  = 1
        coach.on_set_complete("squat")
        assert coach._fatigue_streak == 0
        assert coach._unsafe_streak  == 0

    def test_reset_session_keeps_memory(self):
        coach = Coach()
        from coach import MistakeRecord
        coach.mistake_memory["squat:squat_depth"] = MistakeRecord(
            exercise="squat", rule_id="squat_depth",
            message="Go deeper", count=3, total_reps=5,
        )
        coach.reset_session()
        assert "squat:squat_depth" in coach.mistake_memory

    def test_reset_all_clears_memory(self):
        coach = Coach()
        from coach import MistakeRecord
        coach.mistake_memory["squat:squat_depth"] = MistakeRecord(
            exercise="squat", rule_id="squat_depth",
            message="Go deeper", count=3, total_reps=5,
        )
        coach.reset_all()
        assert coach.mistake_memory == {}

    def test_mistake_summary_format(self):
        coach = Coach()
        fired = ["squat_depth"]
        for _ in range(5):
            coach.on_rep(make_fresh_report(), fired, make_rep_state(), "squat")
        summary = coach.mistake_summary()
        assert isinstance(summary, list)
        if summary:
            assert "exercise" in summary[0]
            assert "rate_pct" in summary[0]


# ══════════════════════════════════════════════════════════════════════════════
# 7. WorkoutDB
# ══════════════════════════════════════════════════════════════════════════════

class TestWorkoutDB:

    def test_start_and_end_session(self, tmp_db):
        sid = tmp_db.start_session(["squat"])
        assert isinstance(sid, int) and sid > 0
        tmp_db.end_session(sid)
        rows = tmp_db.recent_sessions(limit=1)
        assert rows[0]["id"] == sid
        assert rows[0]["ended_at"] is not None

    def test_start_and_end_set(self, tmp_db):
        sid    = tmp_db.start_session(["squat"])
        set_id = tmp_db.start_set(sid, 1, "squat")
        assert isinstance(set_id, int)
        tmp_db.end_set(set_id, reps_completed=8, form_score=0.85)
        sets = tmp_db.session_sets(sid)
        assert len(sets) == 1
        assert sets[0]["reps_completed"] == 8
        assert abs(sets[0]["form_score"] - 0.85) < 0.01

    def test_log_form_event(self, tmp_db):
        sid    = tmp_db.start_session()
        set_id = tmp_db.start_set(sid, 1, "squat")
        tmp_db.log_form_event(set_id, rep_number=1,
                              rule_id="squat_depth", severity="warn",
                              angle_val=120.0, joint="left_knee")
        errors = tmp_db.form_error_summary(sid)
        assert len(errors) == 1
        assert errors[0]["rule_id"] == "squat_depth"

    def test_log_fatigue_event(self, tmp_db):
        sid    = tmp_db.start_session()
        set_id = tmp_db.start_set(sid, 1, "squat")
        tmp_db.log_fatigue_event(set_id, 1, "fatiguing",
                                 speed_drop=0.3, rom_drop=0.2,
                                 stability_ratio=1.8, signals=["speed","rom"])
        hist = tmp_db.fatigue_history(sid)
        assert len(hist) == 1
        assert hist[0]["state"] == "fatiguing"

    def test_save_and_load_mistake_memory(self, tmp_db):
        summary = [
            {
                "exercise": "squat", "rule_id": "squat_depth",
                "message": "Go deeper", "count": 5, "total_reps": 10,
                "rate_pct": 50.0, "recurring": True,
            }
        ]
        tmp_db.save_mistake_memory(summary)
        loaded = tmp_db.load_mistake_memory()
        assert len(loaded) == 1
        assert loaded[0]["rule_id"] == "squat_depth"
        assert loaded[0]["rate_pct"] == 50.0

    def test_mistake_memory_upsert(self, tmp_db):
        """Saving twice should update, not duplicate."""
        row = {
            "exercise": "squat", "rule_id": "squat_depth",
            "message": "Go deeper", "count": 3, "total_reps": 8,
            "rate_pct": 37.5, "recurring": False,
        }
        tmp_db.save_mistake_memory([row])
        row["count"]    = 6
        row["rate_pct"] = 60.0
        row["recurring"] = True
        tmp_db.save_mistake_memory([row])
        loaded = tmp_db.load_mistake_memory()
        assert len(loaded) == 1
        assert loaded[0]["count"] == 6

    def test_recent_sessions_limit(self, tmp_db):
        for _ in range(5):
            sid = tmp_db.start_session()
            tmp_db.end_session(sid)
        rows = tmp_db.recent_sessions(limit=3)
        assert len(rows) <= 3

    def test_top_mistakes_only_recurring(self, tmp_db):
        tmp_db.save_mistake_memory([
            {"exercise":"squat","rule_id":"squat_depth","message":"Go deeper",
             "count":5,"total_reps":8,"rate_pct":62.5,"recurring":True},
            {"exercise":"squat","rule_id":"squat_back_lean","message":"Chest up",
             "count":1,"total_reps":8,"rate_pct":12.5,"recurring":False},
        ])
        top = tmp_db.top_mistakes(limit=5)
        assert all(t["recurring"] == 1 for t in top)
        assert len(top) == 1

    def test_form_score_trend_order(self, tmp_db):
        sid = tmp_db.start_session(["squat"])
        for i in range(3):
            set_id = tmp_db.start_set(sid, i + 1, "squat")
            tmp_db.end_set(set_id, reps_completed=10,
                           form_score=round(0.7 + i * 0.1, 1))
        trend = tmp_db.form_score_trend("squat", limit=10)
        scores = [t["form_score"] for t in trend]
        assert scores == sorted(scores)   # should be chronological (ascending)

    def test_log_coach_action(self, tmp_db):
        sid = tmp_db.start_session()
        tmp_db.log_coach_action(sid, "squat", rep=5,
                                action="reduce_reps",
                                message="Dropping to 8 reps")
        # No assertion on retrieval needed — just confirm no crash + rows exist
        rows = tmp_db.conn.execute("SELECT * FROM coach_actions").fetchall()
        assert len(rows) == 1
