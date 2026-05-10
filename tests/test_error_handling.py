"""
tests/test_error_handling.py
-----------------------------
Tests for error_handling.py

Run:
    pytest tests/test_error_handling.py -v
"""

import sys
import os
import time
import logging
import pytest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from error_handling import (
    safe_call, retry,
    SafeDB, SafePoseEngine,
    graceful_shutdown,
    validate_angle, validate_exercise,
    CameraError, DatabaseError, CalibrationError,
    FitnessTrackerError, setup_logging,
)


# ══════════════════════════════════════════════════════════════════════════════
# safe_call decorator
# ══════════════════════════════════════════════════════════════════════════════

class TestSafeCall:

    def test_returns_value_on_success(self):
        @safe_call(fallback=-1)
        def good():
            return 42
        assert good() == 42

    def test_returns_fallback_on_exception(self):
        @safe_call(fallback="fallback")
        def bad():
            raise ValueError("boom")
        assert bad() == "fallback"

    def test_fallback_none_by_default(self):
        @safe_call()
        def bad():
            raise RuntimeError("oops")
        assert bad() is None

    def test_only_catches_specified_exceptions(self):
        @safe_call(fallback=0, exceptions=(ValueError,))
        def bad():
            raise TypeError("wrong type")
        with pytest.raises(TypeError):
            bad()

    def test_passes_args_through(self):
        @safe_call(fallback=0)
        def add(a, b):
            return a + b
        assert add(3, 4) == 7

    def test_passes_kwargs_through(self):
        @safe_call(fallback="")
        def greet(name="world"):
            return f"hello {name}"
        assert greet(name="trainer") == "hello trainer"

    def test_preserves_function_name(self):
        @safe_call(fallback=None)
        def my_func():
            pass
        assert my_func.__name__ == "my_func"


# ══════════════════════════════════════════════════════════════════════════════
# retry decorator
# ══════════════════════════════════════════════════════════════════════════════

class TestRetry:

    def test_succeeds_on_first_try(self):
        calls = []
        @retry(times=3, delay=0)
        def func():
            calls.append(1)
            return "ok"
        result = func()
        assert result == "ok"
        assert len(calls) == 1

    def test_retries_on_failure_then_succeeds(self):
        calls = []
        @retry(times=3, delay=0)
        def func():
            calls.append(1)
            if len(calls) < 3:
                raise IOError("not yet")
            return "done"
        assert func() == "done"
        assert len(calls) == 3

    def test_raises_after_all_attempts(self):
        @retry(times=3, delay=0)
        def always_fails():
            raise ValueError("always")
        with pytest.raises(ValueError):
            always_fails()

    def test_calls_on_fail_callback(self):
        called = []
        @retry(times=2, delay=0, on_fail=lambda: called.append(True))
        def always_fails():
            raise RuntimeError("fail")
        with pytest.raises(RuntimeError):
            always_fails()
        assert called == [True]

    def test_only_retries_specified_exceptions(self):
        attempts = []
        @retry(times=3, delay=0, exceptions=(IOError,))
        def func():
            attempts.append(1)
            raise TypeError("wrong type")
        with pytest.raises(TypeError):
            func()
        assert len(attempts) == 1   # should not retry TypeError


# ══════════════════════════════════════════════════════════════════════════════
# validate_angle
# ══════════════════════════════════════════════════════════════════════════════

class TestValidateAngle:

    def test_valid_angle_returned(self):
        assert validate_angle(90.0) == 90.0

    def test_zero_is_valid(self):
        assert validate_angle(0.0) == 0.0

    def test_180_is_valid(self):
        assert validate_angle(180.0) == 180.0

    def test_none_returns_none(self):
        assert validate_angle(None) is None

    def test_negative_returns_none(self):
        assert validate_angle(-5.0) is None

    def test_above_180_returns_none(self):
        assert validate_angle(181.0) is None

    def test_string_number_coerced(self):
        assert validate_angle("90.5") == pytest.approx(90.5)

    def test_non_numeric_returns_none(self):
        assert validate_angle("bad") is None

    def test_integer_accepted(self):
        assert validate_angle(120) == 120.0


# ══════════════════════════════════════════════════════════════════════════════
# validate_exercise
# ══════════════════════════════════════════════════════════════════════════════

class TestValidateExercise:

    def test_valid_exercise_returned(self):
        assert validate_exercise("squat") == "squat"

    def test_all_known_exercises_pass(self):
        from rep_counter import EXERCISE_CONFIG
        for ex in EXERCISE_CONFIG:
            assert validate_exercise(ex) == ex

    def test_unknown_exercise_raises(self):
        with pytest.raises(CalibrationError):
            validate_exercise("deadlift")

    def test_empty_string_raises(self):
        with pytest.raises(CalibrationError):
            validate_exercise("")


# ══════════════════════════════════════════════════════════════════════════════
# SafeDB
# ══════════════════════════════════════════════════════════════════════════════

class TestSafeDB:

    def test_opens_successfully(self, tmp_path):
        db = SafeDB(path=tmp_path / "test.db")
        assert db.is_available
        db.close()

    def test_start_session_returns_id(self, tmp_path):
        db  = SafeDB(path=tmp_path / "test.db")
        sid = db.start_session(["squat"])
        assert isinstance(sid, int)
        db.close()

    def test_start_set_returns_id(self, tmp_path):
        db     = SafeDB(path=tmp_path / "test.db")
        sid    = db.start_session(["squat"])
        set_id = db.start_set(sid, 1, "squat")
        assert isinstance(set_id, int)
        db.close()

    def test_full_lifecycle_no_crash(self, tmp_path):
        db     = SafeDB(path=tmp_path / "test.db")
        sid    = db.start_session(["squat"])
        set_id = db.start_set(sid, 1, "squat")
        db.log_form_event(set_id, rep_number=1, rule_id="squat_depth", severity="warn")
        db.log_fatigue_event(set_id, rep_number=1, state="fresh",
                             speed_drop=0.0, rom_drop=0.0,
                             stability_ratio=1.0, signals=[])
        db.end_set(set_id, reps_completed=8, form_score=0.9)
        db.end_session(sid)
        db.close()

    def test_none_session_id_skips_set(self, tmp_path):
        db  = SafeDB(path=tmp_path / "test.db")
        sid = db.start_set(None, 1, "squat")
        assert sid is None
        db.close()

    def test_none_set_id_skips_log(self, tmp_path):
        db = SafeDB(path=tmp_path / "test.db")
        # Should silently no-op, not raise
        db.log_form_event(None, rep_number=1, rule_id="x", severity="warn")
        db.log_fatigue_event(None, rep_number=1, state="fresh")
        db.close()

    def test_save_and_load_mistake_memory(self, tmp_path):
        db = SafeDB(path=tmp_path / "test.db")
        db.save_mistake_memory([{
            "exercise": "squat", "rule_id": "squat_depth",
            "message": "Go deeper", "count": 3, "total_reps": 8,
            "rate_pct": 37.5, "recurring": False,
        }])
        loaded = db.load_mistake_memory()
        assert len(loaded) == 1
        assert loaded[0]["rule_id"] == "squat_depth"
        db.close()

    def test_unavailable_db_returns_safe_defaults(self, tmp_path):
        """Simulate a broken DB by patching _available to False."""
        db = SafeDB(path=tmp_path / "test.db")
        db._available = False

        assert db.start_session()         is None
        assert db.start_set(1, 1, "squat") is None
        assert db.load_mistake_memory()   == []
        assert db.recent_sessions()       == []
        db.close()

    def test_double_close_no_crash(self, tmp_path):
        db = SafeDB(path=tmp_path / "test.db")
        db.close()
        db.close()   # second close must not raise


# ══════════════════════════════════════════════════════════════════════════════
# SafePoseEngine
# ══════════════════════════════════════════════════════════════════════════════

# ══════════════════════════════════════════════════════════════════════════════
# SafePoseEngine
# ══════════════════════════════════════════════════════════════════════════════

class MockPoseEngine:
    """Minimal stand-in for PoseEngine — no MediaPipe required."""
    def __init__(self):
        self.released = False

    def process_frame(self, frame, draw_overlay=True):
        return None, None, frame.copy()

    def release(self):
        self.released = True


class MockPoseEngineExploding(MockPoseEngine):
    """Always raises on process_frame."""
    def process_frame(self, frame, draw_overlay=True):
        raise RuntimeError("MediaPipe exploded")


def make_safe_engine(mock=None):
    """Build a SafePoseEngine with a mocked inner engine, bypassing MediaPipe."""
    engine = object.__new__(SafePoseEngine)
    engine._engine            = mock or MockPoseEngine()
    engine._consecutive_fails = 0
    engine._total_fails       = 0
    return engine


class TestSafePoseEngine:

    def test_none_frame_returns_none(self):
        engine = make_safe_engine()
        kp, angles, out = engine.process_frame(None)
        assert kp     is None
        assert angles is None
        assert out    is None

    def test_valid_frame_does_not_crash(self):
        engine = make_safe_engine()
        frame  = np.zeros((480, 640, 3), dtype=np.uint8)
        kp, angles, out = engine.process_frame(frame)
        assert out is not None
        assert out.shape == frame.shape

    def test_internal_exception_returns_none_not_crash(self):
        engine = make_safe_engine(mock=MockPoseEngineExploding())
        frame  = np.zeros((480, 640, 3), dtype=np.uint8)
        kp, angles, out = engine.process_frame(frame)
        assert kp     is None
        assert angles is None

    def test_consecutive_fail_counter_increments(self):
        engine = make_safe_engine(mock=MockPoseEngineExploding())
        frame  = np.zeros((480, 640, 3), dtype=np.uint8)
        for _ in range(5):
            engine.process_frame(frame)
        assert engine._total_fails == 5

    def test_release_no_crash(self):
        engine = make_safe_engine()
        engine.release()
        engine.release()   # double release must not raise


# ══════════════════════════════════════════════════════════════════════════════
# graceful_shutdown
# ══════════════════════════════════════════════════════════════════════════════

class TestGracefulShutdown:

    def test_normal_exit_no_exception(self):
        with graceful_shutdown():
            pass   # no crash

    def test_keyboard_interrupt_handled(self):
        """KeyboardInterrupt inside the block should NOT propagate."""
        with graceful_shutdown():
            raise KeyboardInterrupt()

    def test_unexpected_exception_handled(self):
        """Generic exceptions inside the block should NOT propagate."""
        with graceful_shutdown():
            raise RuntimeError("unexpected crash")

    def test_db_end_session_called_on_exit(self, tmp_path):
        """session should be closed even if loop crashes."""
        db  = SafeDB(path=tmp_path / "test.db")
        sid = db.start_session(["squat"])

        with graceful_shutdown(db=db, session_id=sid):
            raise RuntimeError("simulated crash")

        sessions = db.recent_sessions(limit=1)
        assert sessions[0]["ended_at"] is not None
        db.close()

    def test_db_end_session_called_on_keyboard_interrupt(self, tmp_path):
        db  = SafeDB(path=tmp_path / "test.db")
        sid = db.start_session(["squat"])

        with graceful_shutdown(db=db, session_id=sid):
            raise KeyboardInterrupt()

        sessions = db.recent_sessions(limit=1)
        assert sessions[0]["ended_at"] is not None
        db.close()

    def test_works_without_optional_args(self):
        with graceful_shutdown():
            raise ValueError("oops")


# ══════════════════════════════════════════════════════════════════════════════
# Exception hierarchy
# ══════════════════════════════════════════════════════════════════════════════

class TestExceptionHierarchy:

    def test_camera_error_is_fitness_tracker_error(self):
        assert issubclass(CameraError, FitnessTrackerError)

    def test_database_error_is_fitness_tracker_error(self):
        assert issubclass(DatabaseError, FitnessTrackerError)

    def test_calibration_error_is_fitness_tracker_error(self):
        assert issubclass(CalibrationError, FitnessTrackerError)

    def test_fitness_tracker_error_is_exception(self):
        assert issubclass(FitnessTrackerError, Exception)

    def test_can_catch_all_with_base(self):
        for exc_class in (CameraError, DatabaseError, CalibrationError):
            with pytest.raises(FitnessTrackerError):
                raise exc_class("test")


# ══════════════════════════════════════════════════════════════════════════════
# setup_logging
# ══════════════════════════════════════════════════════════════════════════════

class TestSetupLogging:

    def test_returns_logger(self):
        logger = setup_logging("test_logger")
        assert isinstance(logger, logging.Logger)

    def test_idempotent(self):
        """Calling twice should not add duplicate handlers."""
        l1 = setup_logging("idempotent_test")
        n1 = len(l1.handlers)
        l2 = setup_logging("idempotent_test")
        assert len(l2.handlers) == n1

    def test_log_file_created(self):
        from pathlib import Path
        setup_logging("file_test")
        assert Path("logs/file_test.log").exists()
