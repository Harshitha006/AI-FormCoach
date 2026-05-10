"""
error_handling.py
------------------
Centralised error handling for the AI Fitness Trainer.

Provides:
  - Custom exception hierarchy
  - @safe_call decorator   — wraps any function, returns a fallback on failure
  - @retry decorator       — retries flaky operations (e.g. webcam open)
  - SafeCamera             — webcam wrapper that recovers from dropped frames
  - SafeDB                 — database wrapper that survives write failures
  - SafePoseEngine         — pose engine wrapper that never crashes the main loop
  - graceful_shutdown()    — context manager for clean exit on Ctrl+C or crash
  - setup_logging()        — structured file + console logging

Import in demo_module4.py:
    from error_handling import (
        SafeCamera, SafePoseEngine, SafeDB,
        safe_call, setup_logging, graceful_shutdown,
        CameraError, PoseError, DatabaseError,
    )
"""

import cv2
import time
import logging
import functools
import traceback
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Optional, TypeVar

F = TypeVar("F", bound=Callable[..., Any])

# ─── Logging setup ─────────────────────────────────────────────────────────────

LOG_DIR = Path("logs")

def setup_logging(name: str = "fitness_trainer", level: int = logging.INFO) -> logging.Logger:
    """
    Configure structured logging to both console and rotating file.

    Usage:
        log = setup_logging()
        log.info("Session started")
        log.warning("Webcam frame dropped")
        log.error("DB write failed", exc_info=True)
    """
    LOG_DIR.mkdir(exist_ok=True)

    log = logging.getLogger(name)
    log.setLevel(level)

    if log.handlers:
        return log   # already configured

    fmt = logging.Formatter(
        "%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.WARNING)   # only warnings+ to terminal during workout
    ch.setFormatter(fmt)

    # File handler — full debug log
    fh = logging.FileHandler(LOG_DIR / f"{name}.log", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    log.addHandler(ch)
    log.addHandler(fh)
    return log


log = setup_logging()


# ─── Custom exceptions ─────────────────────────────────────────────────────────

class FitnessTrackerError(Exception):
    """Base class for all fitness tracker errors."""

class CameraError(FitnessTrackerError):
    """Webcam could not be opened or dropped frames beyond threshold."""

class PoseError(FitnessTrackerError):
    """MediaPipe pose estimation failure."""

class DatabaseError(FitnessTrackerError):
    """SQLite read or write failure."""

class CalibrationError(FitnessTrackerError):
    """Angle thresholds or model not calibrated for this user."""


# ─── Decorators ────────────────────────────────────────────────────────────────

def safe_call(fallback: Any = None, exceptions=(Exception,), log_level: str = "warning"):
    """
    Decorator. If the wrapped function raises, log it and return `fallback`.

    Usage:
        @safe_call(fallback=None)
        def risky_operation():
            ...

        @safe_call(fallback=False, exceptions=(IOError, OSError))
        def write_to_disk():
            ...
    """
    def decorator(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except exceptions as e:
                getattr(log, log_level)(
                    f"{func.__qualname__} failed: {e}",
                    exc_info=(log_level == "error"),
                )
                return fallback
        return wrapper  # type: ignore
    return decorator


def retry(
    times: int = 3,
    delay: float = 1.0,
    exceptions: tuple = (Exception,),
    on_fail: Optional[Callable] = None,
):
    """
    Decorator. Retries the function up to `times` attempts with `delay` seconds between.
    If all attempts fail, the last exception is re-raised (or on_fail() is called).

    Usage:
        @retry(times=3, delay=0.5, exceptions=(cv2.error,))
        def open_webcam():
            ...
    """
    def decorator(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            last_exc = None
            for attempt in range(1, times + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exc = e
                    log.warning(f"{func.__qualname__} attempt {attempt}/{times} failed: {e}")
                    if attempt < times:
                        time.sleep(delay)
            if on_fail:
                on_fail()
            raise last_exc  # type: ignore
        return wrapper  # type: ignore
    return decorator


# ─── SafeCamera ───────────────────────────────────────────────────────────────

class SafeCamera:
    """
    Webcam wrapper that:
      - Retries opening on failure
      - Skips dropped frames silently (up to max_dropped_frames in a row)
      - Raises CameraError only when the camera is unrecoverable
      - Provides a context manager interface

    Usage:
        with SafeCamera(index=0) as cam:
            while True:
                frame = cam.read()
                if frame is None:
                    continue   # dropped frame — already logged
                cv2.imshow("feed", frame)
    """

    MAX_DROPPED_FRAMES = 10       # consecutive dropped frames before giving up
    OPEN_RETRIES       = 3
    OPEN_RETRY_DELAY   = 1.0

    def __init__(self, index: int = 0, width: int = 640, height: int = 480, fps: int = 30):
        self.index           = index
        self.width           = width
        self.height          = height
        self.fps             = fps
        self._cap: Optional[cv2.VideoCapture] = None
        self._dropped        = 0
        self._total_frames   = 0
        self._total_dropped  = 0
        self._open()

    def _open(self):
        for attempt in range(1, self.OPEN_RETRIES + 1):
            cap = cv2.VideoCapture(self.index)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                cap.set(cv2.CAP_PROP_FPS,          self.fps)
                self._cap    = cap
                self._dropped = 0
                log.info(f"Camera {self.index} opened on attempt {attempt}")
                return
            log.warning(f"Camera {self.index} open attempt {attempt}/{self.OPEN_RETRIES} failed")
            time.sleep(self.OPEN_RETRY_DELAY)

        raise CameraError(
            f"Cannot open camera index {self.index} after {self.OPEN_RETRIES} attempts. "
            "Check that no other app is using it."
        )

    def read(self) -> Optional[Any]:
        """
        Read one frame. Returns the frame or None on a dropped frame.
        Raises CameraError if too many consecutive frames are dropped.
        """
        if self._cap is None:
            raise CameraError("Camera not initialised.")

        ret, frame = self._cap.read()
        self._total_frames += 1

        if not ret or frame is None:
            self._dropped       += 1
            self._total_dropped += 1
            log.debug(f"Dropped frame ({self._dropped} consecutive)")

            if self._dropped >= self.MAX_DROPPED_FRAMES:
                log.warning("Too many dropped frames — attempting camera reopen")
                self._cap.release()
                try:
                    self._open()
                except CameraError:
                    raise CameraError(
                        f"Camera {self.index} unrecoverable after "
                        f"{self._total_dropped} total dropped frames."
                    )
            return None

        self._dropped = 0
        return frame

    def drop_rate(self) -> float:
        """Fraction of frames dropped so far."""
        return self._total_dropped / max(self._total_frames, 1)

    def release(self):
        if self._cap:
            self._cap.release()
            self._cap = None
            log.info(f"Camera {self.index} released. "
                     f"Drop rate: {self.drop_rate():.1%}")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.release()


# ─── SafePoseEngine ───────────────────────────────────────────────────────────

class SafePoseEngine:
    """
    Wraps PoseEngine so that a MediaPipe crash or bad frame never propagates
    to the main loop. Returns (None, None, frame) on any failure.

    Usage:
        engine = SafePoseEngine()
        kp, angles, out = engine.process_frame(frame)
        # kp / angles may be None — always check before use
    """

    MAX_CONSECUTIVE_FAILURES = 30   # ~1 second at 30fps before logging an error

    def __init__(self, **pose_kwargs):
        from pose_engine import PoseEngine
        self._engine             = PoseEngine(**pose_kwargs)
        self._consecutive_fails  = 0
        self._total_fails        = 0

    def process_frame(self, frame, draw_overlay: bool = True):
        """
        Safe wrapper around PoseEngine.process_frame().
        Returns (keypoints, angles, annotated_frame).
        keypoints and angles are None if pose detection failed.
        """
        if frame is None:
            return None, None, frame

        try:
            kp, angles, out = self._engine.process_frame(frame, draw_overlay)
            self._consecutive_fails = 0
            return kp, angles, out

        except Exception as e:
            self._consecutive_fails += 1
            self._total_fails       += 1

            if self._consecutive_fails == 1:
                log.warning(f"Pose engine error: {e}")
            elif self._consecutive_fails >= self.MAX_CONSECUTIVE_FAILURES:
                log.error(
                    f"Pose engine failing on {self._consecutive_fails} consecutive frames. "
                    f"Total failures: {self._total_fails}. Error: {e}"
                )
                self._consecutive_fails = 0   # reset to avoid log spam

            return None, None, frame.copy()

    def release(self):
        try:
            self._engine.release()
        except Exception as e:
            log.warning(f"Pose engine release error: {e}")


# ─── SafeDB ───────────────────────────────────────────────────────────────────

class SafeDB:
    """
    Wraps WorkoutDB so that any write failure is logged and swallowed,
    never crashing the main workout loop.

    Reads that fail return None or [] rather than raising.

    Usage:
        db = SafeDB()
        session_id = db.start_session(["squat"])   # None if DB unavailable
        db.log_fatigue_event(...)                  # silently no-ops on failure
    """

    def __init__(self, **db_kwargs):
        from database import WorkoutDB
        self._db: Optional[Any] = None
        self._available         = False
        try:
            self._db        = WorkoutDB(**db_kwargs)
            self._available = True
            log.info("Database opened successfully")
        except Exception as e:
            log.error(f"Database unavailable: {e}. Workout will run without persistence.")

    def _wrap(self, method_name: str, fallback=None, *args, **kwargs):
        """Call a WorkoutDB method safely. Return fallback on any error."""
        if not self._available or self._db is None:
            return fallback
        try:
            return getattr(self._db, method_name)(*args, **kwargs)
        except Exception as e:
            log.warning(f"DB.{method_name} failed: {e}")
            return fallback

    # ── Delegated methods (all safe) ──────────────────────────────────────────

    def start_session(self, exercises=None) -> Optional[int]:
        return self._wrap("start_session", None, exercises)

    def end_session(self, session_id):
        if session_id: self._wrap("end_session", None, session_id)

    def start_set(self, session_id, set_number, exercise) -> Optional[int]:
        if not session_id: return None
        return self._wrap("start_set", None, session_id, set_number, exercise)

    def end_set(self, set_id, **kwargs):
        if set_id: self._wrap("end_set", None, set_id, **kwargs)

    def log_form_event(self, set_id, **kwargs):
        if set_id: self._wrap("log_form_event", None, set_id, **kwargs)

    def log_fatigue_event(self, set_id, **kwargs):
        if set_id: self._wrap("log_fatigue_event", None, set_id, **kwargs)

    def log_coach_action(self, session_id, **kwargs):
        if session_id: self._wrap("log_coach_action", None, session_id, **kwargs)

    def save_mistake_memory(self, summary):
        self._wrap("save_mistake_memory", None, summary)

    def load_mistake_memory(self) -> list:
        return self._wrap("load_mistake_memory", []) or []

    def recent_sessions(self, limit=10) -> list:
        return self._wrap("recent_sessions", [], limit) or []

    def close(self):
        if self._db:
            try:
                self._db.close()
            except Exception as e:
                log.warning(f"DB close error: {e}")

    @property
    def is_available(self) -> bool:
        return self._available


# ─── Graceful shutdown ────────────────────────────────────────────────────────

@contextmanager
def graceful_shutdown(camera=None, engine=None, db=None, session_id=None):
    """
    Context manager for the main workout loop.
    Guarantees cleanup of camera, pose engine, and DB on any exit path —
    including Ctrl+C, uncaught exceptions, and normal completion.

    Usage:
        with graceful_shutdown(camera=cam, engine=eng, db=db, session_id=sid):
            while True:
                frame = cam.read()
                ...
    """
    try:
        yield
    except KeyboardInterrupt:
        log.info("Workout stopped by user (Ctrl+C)")
        print("\nWorkout ended — saving session...")
    except CameraError as e:
        log.error(f"Camera failure: {e}")
        print(f"\nCamera error: {e}")
    except Exception as e:
        log.error(f"Unexpected crash: {e}\n{traceback.format_exc()}")
        print(f"\nUnexpected error: {e}\nCheck logs/ for details.")
    finally:
        if session_id and db:
            db.end_session(session_id)
            log.info("Session saved to database")

        if engine:
            try:
                engine.release()
            except Exception:
                pass

        if camera:
            try:
                camera.release()
            except Exception:
                pass

        try:
            cv2.destroyAllWindows()
        except Exception:
            pass

        log.info("Shutdown complete")


# ─── Input validation helpers ─────────────────────────────────────────────────

def validate_angle(val, joint: str = "joint") -> Optional[float]:
    """
    Validate a joint angle value. Returns the float or None if invalid.
    Logs a warning on bad values so they can be caught during calibration.
    """
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        log.warning(f"Invalid {joint} angle value: {val!r}")
        return None

    if not (0.0 <= f <= 180.0):
        log.debug(f"Out-of-range {joint} angle: {f:.1f}° — ignoring")
        return None

    return f


def validate_exercise(exercise: str) -> str:
    """Return the exercise name if valid, raise CalibrationError otherwise."""
    from rep_counter import EXERCISE_CONFIG
    if exercise not in EXERCISE_CONFIG:
        raise CalibrationError(
            f"Unknown exercise '{exercise}'. "
            f"Valid options: {list(EXERCISE_CONFIG.keys())}"
        )
    return exercise
