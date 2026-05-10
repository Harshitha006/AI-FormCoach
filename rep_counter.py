"""
Module 2a — Rep Counter
------------------------
Responsibilities:
  - Track rep count per exercise using joint angle thresholds
  - Detect direction changes (down → up = 1 rep)
  - Track sets and rest periods
  - Export: RepCounter class used by app.py and coach.py

Supported exercises: squat, push_up, bicep_curl, lunge, shoulder_press
"""

from dataclasses import dataclass, field
from typing import Optional
from pose_engine import JointAngles


# ─── Exercise angle config ─────────────────────────────────────────────────────
# Each exercise defines:
#   joint       : which angle from JointAngles to track
#   down_thresh : angle below this = "down" position
#   up_thresh   : angle above this = "up" position
#   side        : "left", "right", or "avg" (average both sides)

EXERCISE_CONFIG = {
    "squat": {
        "joint": "knee",
        "side": "avg",
        "down_thresh": 90,    # knee bends to ~90° at bottom
        "up_thresh": 160,     # knee nearly straight at top
    },
    "push_up": {
        "joint": "elbow",
        "side": "avg",
        "down_thresh": 90,    # elbows at ~90° at bottom
        "up_thresh": 155,     # arms extended at top
    },
    "bicep_curl": {
        "joint": "elbow",
        "side": "right",      # track dominant arm; flip to "left" if needed
        "down_thresh": 50,    # fully curled
        "up_thresh": 150,     # fully extended
    },
    "lunge": {
        "joint": "knee",
        "side": "left",
        "down_thresh": 95,
        "up_thresh": 160,
    },
    "shoulder_press": {
        "joint": "elbow",
        "side": "avg",
        "down_thresh": 90,
        "up_thresh": 155,
    },
}


# ─── Data structures ───────────────────────────────────────────────────────────

@dataclass
class RepState:
    """Tracks the current position and rep count for one exercise."""
    exercise: str
    reps: int = 0
    sets: int = 0
    position: str = "up"        # "up" or "down"
    target_reps: int = 10
    target_sets: int = 3
    rep_in_progress: bool = False
    last_angle: Optional[float] = None
    angle_history: list = field(default_factory=list)  # last N angles for fatigue module


# ─── RepCounter class ──────────────────────────────────────────────────────────

class RepCounter:
    """
    Counts reps for a given exercise by watching joint angle cross thresholds.

    Usage:
        counter = RepCounter("squat")
        # inside frame loop:
        event = counter.update(angles)
        if event == "rep":
            print(f"Rep {counter.state.reps}")
        elif event == "set_done":
            print("Set complete — rest!")
    """

    ANGLE_HISTORY_SIZE = 30   # keep last 30 angles (~1 second at 30fps)

    def __init__(self, exercise: str, target_reps: int = 10, target_sets: int = 3):
        if exercise not in EXERCISE_CONFIG:
            raise ValueError(
                f"Unknown exercise '{exercise}'. "
                f"Choose from: {list(EXERCISE_CONFIG.keys())}"
            )
        self.exercise = exercise
        self.config = EXERCISE_CONFIG[exercise]
        self.state = RepState(
            exercise=exercise,
            target_reps=target_reps,
            target_sets=target_sets,
        )

    def update(self, angles: JointAngles) -> Optional[str]:
        """
        Feed the latest JointAngles. Returns an event string or None:
          "rep"       — a rep was just completed
          "set_done"  — the target reps for a set were reached
          "workout_done" — all sets completed
          None        — no event, still moving
        """
        angle = self._get_angle(angles)
        if angle is None:
            return None

        # Keep rolling history for fatigue detector (Module 3)
        self.state.angle_history.append(angle)
        if len(self.state.angle_history) > self.ANGLE_HISTORY_SIZE:
            self.state.angle_history.pop(0)
        self.state.last_angle = angle

        cfg = self.config
        event = None

        if self.state.position == "up" and angle < cfg["down_thresh"]:
            self.state.position = "down"
            self.state.rep_in_progress = True

        elif self.state.position == "down" and angle > cfg["up_thresh"]:
            if self.state.rep_in_progress:
                self.state.reps += 1
                self.state.rep_in_progress = False
                event = "rep"

            self.state.position = "up"

            if event == "rep" and self.state.reps >= self.state.target_reps:
                self.state.sets += 1
                self.state.reps = 0
                self.state.position = "up"
                if self.state.sets >= self.state.target_sets:
                    event = "workout_done"
                else:
                    event = "set_done"

        return event

    def _get_angle(self, angles: JointAngles) -> Optional[float]:
        """Extract the relevant angle from JointAngles based on config."""
        joint = self.config["joint"]
        side  = self.config["side"]

        left_val  = getattr(angles, f"left_{joint}",  None)
        right_val = getattr(angles, f"right_{joint}", None)

        if side == "avg":
            if left_val is not None and right_val is not None:
                return (left_val + right_val) / 2
            return left_val or right_val
        elif side == "left":
            return left_val
        else:
            return right_val

    def reset_set(self):
        """Call after a rest period to start the next set."""
        self.state.reps = 0
        self.state.position = "up"
        self.state.rep_in_progress = False

    def override_target(self, reps: int):
        """Coach module calls this to reduce reps mid-set due to fatigue."""
        self.state.target_reps = reps

    @property
    def current_angle(self) -> Optional[float]:
        return self.state.last_angle

    @property
    def progress_text(self) -> str:
        s = self.state
        return (
            f"{self.exercise.replace('_', ' ').title()}  |  "
            f"Rep {s.reps}/{s.target_reps}  |  "
            f"Set {s.sets + 1}/{s.target_sets}"
        )
