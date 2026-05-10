"""
Module 2b — Exercise Classifier
---------------------------------
Responsibilities:
  - Detect which exercise is being performed from joint angle patterns
  - Use a rule-based approach (no ML needed for MVP)
  - Emit a stable classification after N consistent frames to avoid flickering
  - Export: ExerciseClassifier class

How it works:
  Each exercise has a "signature" — a set of angle range conditions that must
  all be True for several consecutive frames before the exercise is confirmed.
  This avoids false positives during transitions.
"""

from collections import Counter
from typing import Optional
from pose_engine import JointAngles


# ─── Exercise signatures ───────────────────────────────────────────────────────
# Each entry is a list of (angle_field, min, max) conditions.
# All conditions must be True for the frame to match that exercise.
# Ranges are designed for mid-movement (not fully up or fully down).

EXERCISE_SIGNATURES: dict[str, list[tuple]] = {
    "squat": [
        # Knees significantly bent, hips below threshold
        ("left_knee",  60, 150),
        ("right_knee", 60, 150),
        ("left_hip",   60, 140),
    ],
    "push_up": [
        # Body roughly horizontal — hips close to 180°, elbows bent
        ("left_elbow",  60, 150),
        ("right_elbow", 60, 150),
        ("left_hip",    150, 180),   # body flat
        ("back_angle",  150, 180),
    ],
    "bicep_curl": [
        # Elbow doing most of the work, shoulder relatively still
        ("right_elbow", 40, 155),
        ("right_shoulder", 0, 60),   # upper arm close to body
    ],
    "lunge": [
        # One knee very bent, other more extended
        ("left_knee",  60, 130),
        ("right_knee", 130, 180),
        ("left_hip",   80, 140),
    ],
    "shoulder_press": [
        # Elbows bent, shoulders elevated (wide shoulder angle)
        ("left_elbow",   60, 130),
        ("right_elbow",  60, 130),
        ("left_shoulder", 60, 130),
        ("right_shoulder", 60, 130),
    ],
}

UNKNOWN = "unknown"


# ─── ExerciseClassifier class ──────────────────────────────────────────────────

class ExerciseClassifier:
    """
    Rule-based exercise classifier using joint angle signatures.

    Usage:
        classifier = ExerciseClassifier()
        # inside frame loop:
        exercise = classifier.update(angles)
        # exercise is a stable string like "squat" or "unknown"
    """

    CONFIRMATION_FRAMES = 12    # frames needed before emitting a new label
    HISTORY_SIZE = 20           # sliding window for majority-vote stability

    def __init__(self, allowed: Optional[list[str]] = None):
        """
        allowed: optionally restrict classification to a subset of exercises.
                 e.g. allowed=["squat", "lunge"] for leg day.
        """
        self.allowed = allowed or list(EXERCISE_SIGNATURES.keys())
        self._frame_history: list[str] = []
        self._confirmed: str = UNKNOWN
        self._candidate: str = UNKNOWN
        self._candidate_count: int = 0

    def update(self, angles: Optional[JointAngles]) -> str:
        """
        Feed the latest JointAngles. Returns the current confirmed exercise label.
        Stable — won't flicker on every frame.
        """
        if angles is None:
            return self._confirmed

        raw = self._classify_frame(angles)

        # Accumulate into history
        self._frame_history.append(raw)
        if len(self._frame_history) > self.HISTORY_SIZE:
            self._frame_history.pop(0)

        # Majority vote over recent history
        if len(self._frame_history) >= self.CONFIRMATION_FRAMES:
            vote = Counter(self._frame_history).most_common(1)[0][0]
            self._confirmed = vote

        return self._confirmed

    def _classify_frame(self, angles: JointAngles) -> str:
        """Check each exercise signature against current angles. Return best match."""
        scores: dict[str, int] = {}

        for exercise, conditions in EXERCISE_SIGNATURES.items():
            if exercise not in self.allowed:
                continue
            matched = 0
            for field_name, lo, hi in conditions:
                val = getattr(angles, field_name, None)
                if val is not None and lo <= val <= hi:
                    matched += 1
            # Score = fraction of conditions met
            scores[exercise] = matched / len(conditions)

        if not scores:
            return UNKNOWN

        best_exercise = max(scores, key=lambda e: scores[e])
        best_score = scores[best_exercise]

        # Require at least 75% of conditions to match
        return best_exercise if best_score >= 0.75 else UNKNOWN

    def reset(self):
        self._frame_history.clear()
        self._confirmed = UNKNOWN

    @property
    def label(self) -> str:
        return self._confirmed

    @property
    def is_known(self) -> bool:
        return self._confirmed != UNKNOWN
