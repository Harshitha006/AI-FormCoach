"""
ml_classifier.py — ML-based Exercise Classifier
-------------------------------------------------
Drop-in replacement for ExerciseClassifier (exercise_classifier.py).

Uses the model bundle saved by train_classifier.py.
Falls back to the rule-based ExerciseClassifier if the model file is missing.

Usage:
    # In demo_module4.py, replace:
    from exercise_classifier import ExerciseClassifier
    classifier = ExerciseClassifier()

    # With:
    from ml_classifier import MLClassifier
    classifier = MLClassifier()

    # The API is identical — just call classifier.update(angles)
"""

import pickle
import numpy as np
from collections import Counter
from pathlib import Path
from typing import Optional

from pose_engine import JointAngles

MODEL_FILE = Path("data/classifier.pkl")
UNKNOWN    = "unknown"


# ─── Feature extraction (must match collect_data.py exactly) ──────────────────

from pose_engine import LM

FEATURE_LANDMARKS = [
    LM["left_shoulder"],  LM["right_shoulder"],
    LM["left_elbow"],     LM["right_elbow"],
    LM["left_wrist"],     LM["right_wrist"],
    LM["left_hip"],       LM["right_hip"],
    LM["left_knee"],      LM["right_knee"],
    LM["left_ankle"],     LM["right_ankle"],
]


def _angles_to_feature_vector(angles: JointAngles) -> np.ndarray:
    """
    Build the angle-only portion of the feature vector from JointAngles.
    Used when full landmark data is unavailable (e.g. from JointAngles alone).
    Pads landmark features with zeros.
    """
    # Landmark portion: 12 landmarks × 3 values = 36 zeros
    lm_features = [0.0] * (len(FEATURE_LANDMARKS) * 3)

    angle_features = [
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
    ]

    return np.array(lm_features + angle_features, dtype=np.float32)


def _full_feature_vector(landmarks, angles: JointAngles) -> np.ndarray:
    """
    Build the full feature vector from MediaPipe landmarks + JointAngles.
    Call this when you have access to raw landmarks (kp.landmarks).
    """
    features = []
    for idx in FEATURE_LANDMARKS:
        lm = landmarks[idx]
        features.extend([lm.x, lm.y, lm.visibility])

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

    return np.array(features, dtype=np.float32)


# ─── MLClassifier ─────────────────────────────────────────────────────────────

class MLClassifier:
    """
    ML-based exercise classifier. Drop-in replacement for ExerciseClassifier.

    Loads the model bundle from data/classifier.pkl.
    If the file doesn't exist, falls back to the rule-based classifier.

    Key differences from rule-based:
      - Uses trained weights, not hand-crafted angle thresholds
      - Returns per-class probabilities → confidence score
      - Smoothing still applied (majority vote over last N frames)
      - Falls back gracefully if model is missing or corrupt

    Usage:
        clf = MLClassifier()
        # Each frame:
        label = clf.update(angles)              # angles-only mode
        label = clf.update(angles, kp)          # full landmark mode (more accurate)
    """

    HISTORY_SIZE        = 20    # smoothing window (frames)
    CONFIDENCE_THRESHOLD = 0.45  # minimum probability to accept a prediction
    CONFIRMATION_FRAMES = 10    # frames needed to switch label

    def __init__(self, model_path: Path = MODEL_FILE, allowed: Optional[list] = None):
        self._model       = None
        self._scaler      = None
        self._le          = None
        self._classes: list = []
        self._fallback    = None
        self._using_ml    = False
        self._allowed     = allowed

        self._history: list[str] = []
        self._confirmed: str     = UNKNOWN

        self._load_model(model_path)

    def _load_model(self, path: Path):
        if not path.exists():
            print(f"[MLClassifier] Model not found at {path}. "
                  "Using rule-based fallback. Run train_classifier.py to build a model.")
            self._init_fallback()
            return

        try:
            with open(path, "rb") as f:
                bundle = pickle.load(f)

            self._model   = bundle["model"]
            self._scaler  = bundle["scaler"]
            self._le      = bundle["label_encoder"]
            self._classes = bundle["classes"]
            self._using_ml = True

            if self._allowed:
                self._classes = [c for c in self._classes if c in self._allowed or c == UNKNOWN]

            print(f"[MLClassifier] Loaded model. "
                  f"Classes: {self._classes}  "
                  f"Val acc: {bundle.get('val_accuracy', '?'):.3f}  "
                  f"CV acc: {bundle.get('cv_accuracy', '?'):.3f}")

        except Exception as e:
            print(f"[MLClassifier] Failed to load model ({e}). Using fallback.")
            self._init_fallback()

    def _init_fallback(self):
        from exercise_classifier import ExerciseClassifier
        self._fallback = ExerciseClassifier(allowed=self._allowed)
        self._using_ml = False

    # ── Public API ────────────────────────────────────────────────────────────

    def update(
        self,
        angles: Optional[JointAngles],
        kp=None,           # Keypoints object (optional — for full landmark mode)
    ) -> str:
        """
        Classify current frame. Returns stable label string.

        angles : JointAngles from PoseEngine
        kp     : Keypoints from PoseEngine (optional — improves accuracy when provided)
        """
        if angles is None:
            return self._confirmed

        if not self._using_ml:
            # Delegate to rule-based fallback
            self._confirmed = self._fallback.update(angles)
            return self._confirmed

        # Build feature vector
        if kp is not None and hasattr(kp, "landmarks"):
            fv = _full_feature_vector(kp.landmarks, angles)
        else:
            fv = _angles_to_feature_vector(angles)

        raw = self._classify_frame(fv)

        # Smoothing via history
        self._history.append(raw)
        if len(self._history) > self.HISTORY_SIZE:
            self._history.pop(0)

        if len(self._history) >= self.CONFIRMATION_FRAMES:
            vote = Counter(self._history).most_common(1)[0][0]
            self._confirmed = vote

        return self._confirmed

    def _classify_frame(self, fv: np.ndarray) -> str:
        """Run one frame through the model. Returns class label or 'unknown'."""
        try:
            fv_scaled = self._scaler.transform(fv.reshape(1, -1))
            probs     = self._model.predict_proba(fv_scaled)[0]
            best_idx  = int(np.argmax(probs))
            best_prob = float(probs[best_idx])
            best_cls  = self._le.inverse_transform([best_idx])[0]

            if best_prob < self.CONFIDENCE_THRESHOLD:
                return UNKNOWN

            if self._allowed and best_cls not in self._allowed and best_cls != UNKNOWN:
                # Remap to best allowed class
                allowed_indices = [
                    i for i, c in enumerate(self._le.classes_)
                    if c in (self._allowed or [])
                ]
                if not allowed_indices:
                    return UNKNOWN
                best_allowed = max(allowed_indices, key=lambda i: probs[i])
                if probs[best_allowed] < self.CONFIDENCE_THRESHOLD:
                    return UNKNOWN
                best_cls = self._le.inverse_transform([best_allowed])[0]

            return best_cls

        except Exception as e:
            return UNKNOWN

    def predict_proba(self, angles: JointAngles, kp=None) -> dict:
        """
        Return per-class probabilities for the current frame.
        Useful for dashboard confidence bars.
        Returns {} if model unavailable.
        """
        if not self._using_ml or angles is None:
            return {}

        fv = (_full_feature_vector(kp.landmarks, angles)
              if kp is not None and hasattr(kp, "landmarks")
              else _angles_to_feature_vector(angles))

        try:
            fv_s  = self._scaler.transform(fv.reshape(1, -1))
            probs = self._model.predict_proba(fv_s)[0]
            return {
                cls: round(float(p), 3)
                for cls, p in zip(self._le.classes_, probs)
            }
        except Exception:
            return {}

    def reset(self):
        self._history.clear()
        self._confirmed = UNKNOWN
        if self._fallback:
            self._fallback.reset()

    @property
    def label(self) -> str:
        return self._confirmed

    @property
    def is_known(self) -> bool:
        return self._confirmed != UNKNOWN

    @property
    def using_ml(self) -> bool:
        return self._using_ml

    @property
    def model_info(self) -> dict:
        if not self._using_ml:
            return {"mode": "rule-based fallback"}
        return {
            "mode":    "ml",
            "classes": self._classes,
            "type":    type(self._model).__name__,
        }
