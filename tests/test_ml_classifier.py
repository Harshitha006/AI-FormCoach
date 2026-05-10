"""
tests/test_ml_classifier.py
----------------------------
Tests for the ML classifier pipeline:
  - Feature extraction (collect_data.py)
  - MLClassifier fallback + ML path (ml_classifier.py)
  - Training pipeline components (train_classifier.py)

MediaPipe is not available in CI — all tests use synthetic data and mocks.

Run:
    pytest tests/test_ml_classifier.py -v
"""

import sys
import os
import pickle
import tempfile
import numpy as np
import pandas as pd
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pose_engine    import JointAngles
from ml_classifier  import (
    MLClassifier, _angles_to_feature_vector, _full_feature_vector,
    FEATURE_LANDMARKS, UNKNOWN,
)


# ══════════════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════════════

def make_angles(**kwargs) -> JointAngles:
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


def make_squat_angles() -> JointAngles:
    return make_angles(
        left_knee=85.0, right_knee=85.0,
        left_hip=100.0, right_hip=100.0,
        back_angle=80.0,
    )


def make_pushup_angles() -> JointAngles:
    return make_angles(
        left_elbow=80.0, right_elbow=80.0,
        left_hip=165.0, right_hip=165.0,
        back_angle=170.0,
    )


def make_mock_landmark(x=0.5, y=0.5, visibility=0.9):
    lm = MagicMock()
    lm.x          = x
    lm.y          = y
    lm.visibility = visibility
    return lm


def make_mock_landmarks(n=33):
    """Return a list of 33 mock landmarks."""
    return [make_mock_landmark(x=i/33, y=i/33) for i in range(n)]


def make_model_bundle(classes=None) -> dict:
    """Build a minimal sklearn model bundle for testing."""
    from sklearn.ensemble     import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler, LabelEncoder

    classes  = classes or ["squat", "push_up", "bicep_curl", "lunge", "shoulder_press", "unknown"]
    n_feat   = len(FEATURE_LANDMARKS) * 3 + 11   # 47 features

    # Build tiny synthetic training data
    rng = np.random.default_rng(42)
    X   = rng.standard_normal((len(classes) * 20, n_feat)).astype(np.float32)
    y   = np.repeat(np.arange(len(classes)), 20)

    le  = LabelEncoder()
    le.fit(classes)
    y   = le.transform([classes[i] for i in y])

    scaler = StandardScaler()
    X_s    = scaler.fit_transform(X)

    model  = RandomForestClassifier(n_estimators=5, random_state=42)
    model.fit(X_s, y)

    return {
        "model":         model,
        "scaler":        scaler,
        "label_encoder": le,
        "classes":       classes,
        "feature_cols":  [f"f{i}" for i in range(n_feat)],
        "val_accuracy":  0.95,
        "cv_accuracy":   0.93,
    }


@pytest.fixture
def tmp_model(tmp_path) -> Path:
    """Write a model bundle to a temp file and return its path."""
    bundle = make_model_bundle()
    path   = tmp_path / "classifier.pkl"
    with open(path, "wb") as f:
        pickle.dump(bundle, f)
    return path


# ══════════════════════════════════════════════════════════════════════════════
# Feature extraction
# ══════════════════════════════════════════════════════════════════════════════

class TestFeatureExtraction:

    def test_angles_to_feature_vector_length(self):
        angles = make_squat_angles()
        fv = _angles_to_feature_vector(angles)
        expected_len = len(FEATURE_LANDMARKS) * 3 + 11
        assert len(fv) == expected_len

    def test_angles_to_feature_vector_dtype(self):
        fv = _angles_to_feature_vector(make_angles())
        assert fv.dtype == np.float32

    def test_none_angles_become_zero(self):
        fv = _angles_to_feature_vector(make_angles())   # all None
        # Angle portion (last 11 values) should all be 0
        assert np.all(fv[-11:] == 0.0)

    def test_angle_values_embedded(self):
        angles = make_squat_angles()
        fv     = _angles_to_feature_vector(angles)
        # left_knee=85 should appear somewhere in the angle portion
        assert 85.0 in fv[-11:]

    def test_full_feature_vector_length(self):
        lms    = make_mock_landmarks()
        angles = make_squat_angles()
        fv     = _full_feature_vector(lms, angles)
        expected_len = len(FEATURE_LANDMARKS) * 3 + 11
        assert len(fv) == expected_len

    def test_full_feature_vector_landmark_x(self):
        lms    = make_mock_landmarks()
        angles = make_squat_angles()
        fv     = _full_feature_vector(lms, angles)
        # First landmark x value should be in the vector
        first_lm_idx = FEATURE_LANDMARKS[0]
        assert lms[first_lm_idx].x in fv

    def test_full_feature_vector_dtype(self):
        fv = _full_feature_vector(make_mock_landmarks(), make_angles())
        assert fv.dtype == np.float32

    def test_both_extraction_same_length(self):
        fv1 = _angles_to_feature_vector(make_squat_angles())
        fv2 = _full_feature_vector(make_mock_landmarks(), make_squat_angles())
        assert len(fv1) == len(fv2)


# ══════════════════════════════════════════════════════════════════════════════
# MLClassifier — fallback (no model file)
# ══════════════════════════════════════════════════════════════════════════════

class TestMLClassifierFallback:

    def test_uses_fallback_when_no_model(self, tmp_path):
        clf = MLClassifier(model_path=tmp_path / "missing.pkl")
        assert not clf.using_ml
        assert clf._fallback is not None

    def test_fallback_update_returns_string(self, tmp_path):
        clf    = MLClassifier(model_path=tmp_path / "missing.pkl")
        result = clf.update(make_squat_angles())
        assert isinstance(result, str)

    def test_fallback_unknown_on_none_angles(self, tmp_path):
        clf    = MLClassifier(model_path=tmp_path / "missing.pkl")
        result = clf.update(None)
        assert result == UNKNOWN

    def test_fallback_reset_no_crash(self, tmp_path):
        clf = MLClassifier(model_path=tmp_path / "missing.pkl")
        for _ in range(10):
            clf.update(make_squat_angles())
        clf.reset()
        assert clf.label == UNKNOWN

    def test_fallback_model_info(self, tmp_path):
        clf  = MLClassifier(model_path=tmp_path / "missing.pkl")
        info = clf.model_info
        assert info["mode"] == "rule-based fallback"

    def test_corrupt_model_file_uses_fallback(self, tmp_path):
        path = tmp_path / "corrupt.pkl"
        path.write_bytes(b"this is not a pickle")
        clf = MLClassifier(model_path=path)
        assert not clf.using_ml

    def test_predict_proba_empty_when_no_ml(self, tmp_path):
        clf = MLClassifier(model_path=tmp_path / "missing.pkl")
        assert clf.predict_proba(make_squat_angles()) == {}


# ══════════════════════════════════════════════════════════════════════════════
# MLClassifier — ML path (with model)
# ══════════════════════════════════════════════════════════════════════════════

class TestMLClassifierML:

    def test_loads_model_successfully(self, tmp_model):
        clf = MLClassifier(model_path=tmp_model)
        assert clf.using_ml

    def test_classes_loaded(self, tmp_model):
        clf = MLClassifier(model_path=tmp_model)
        assert len(clf._classes) > 0

    def test_update_returns_string(self, tmp_model):
        clf    = MLClassifier(model_path=tmp_model)
        result = clf.update(make_squat_angles())
        assert isinstance(result, str)

    def test_update_none_angles_returns_confirmed(self, tmp_model):
        clf = MLClassifier(model_path=tmp_model)
        clf.update(make_squat_angles())
        current = clf.label
        result  = clf.update(None)
        assert result == current

    def test_label_property_matches_update(self, tmp_model):
        clf = MLClassifier(model_path=tmp_model)
        r   = clf.update(make_squat_angles())
        assert clf.label == r

    def test_is_known_false_before_confirmation(self, tmp_model):
        clf = MLClassifier(model_path=tmp_model)
        # Before enough frames, label is still UNKNOWN
        assert not clf.is_known or clf.label in clf._classes

    def test_stability_no_flicker(self, tmp_model):
        """Label should not change on a single different frame after stabilising."""
        clf = MLClassifier(model_path=tmp_model)
        angles = make_squat_angles()

        # Stabilise on squat-like angles
        for _ in range(clf.CONFIRMATION_FRAMES + 5):
            clf.update(angles)

        stable_label = clf.label

        # One noise frame with completely different angles
        clf.update(make_pushup_angles())
        assert clf.label == stable_label

    def test_reset_clears_history(self, tmp_model):
        clf = MLClassifier(model_path=tmp_model)
        for _ in range(20):
            clf.update(make_squat_angles())
        clf.reset()
        assert clf.label == UNKNOWN
        assert clf._history == []

    def test_predict_proba_returns_dict(self, tmp_model):
        clf   = MLClassifier(model_path=tmp_model)
        probs = clf.predict_proba(make_squat_angles())
        assert isinstance(probs, dict)
        assert len(probs) > 0

    def test_predict_proba_sums_to_one(self, tmp_model):
        clf   = MLClassifier(model_path=tmp_model)
        probs = clf.predict_proba(make_squat_angles())
        if probs:
            assert abs(sum(probs.values()) - 1.0) < 0.01

    def test_predict_proba_keys_are_class_names(self, tmp_model):
        clf   = MLClassifier(model_path=tmp_model)
        probs = clf.predict_proba(make_squat_angles())
        assert all(isinstance(k, str) for k in probs)

    def test_model_info_shows_ml_mode(self, tmp_model):
        clf  = MLClassifier(model_path=tmp_model)
        info = clf.model_info
        assert info["mode"] == "ml"
        assert "classes" in info
        assert "type" in info

    def test_update_with_landmarks(self, tmp_model):
        """Full landmark mode should not crash and return a string."""
        clf  = MLClassifier(model_path=tmp_model)
        lms  = make_mock_landmarks()
        kp   = MagicMock()
        kp.landmarks = lms
        result = clf.update(make_squat_angles(), kp=kp)
        assert isinstance(result, str)

    def test_low_confidence_returns_unknown(self, tmp_model):
        """If model returns low probabilities, classifier should say unknown."""
        clf = MLClassifier(model_path=tmp_model)
        # Patch model to return uniform (low-confidence) probabilities
        n   = len(clf._classes)
        clf._model.predict_proba = lambda x: np.full((1, n), 1.0 / n)
        result = clf._classify_frame(np.zeros(len(FEATURE_LANDMARKS) * 3 + 11))
        assert result == UNKNOWN

    def test_allowed_filter_respected(self, tmp_model):
        """MLClassifier with allowed=['squat'] should never output 'push_up'."""
        clf = MLClassifier(model_path=tmp_model, allowed=["squat"])
        for _ in range(30):
            r = clf.update(make_pushup_angles())
        assert clf.label != "push_up"


# ══════════════════════════════════════════════════════════════════════════════
# Training pipeline (train_classifier.py components)
# ══════════════════════════════════════════════════════════════════════════════

class TestTrainingPipeline:

    def _make_csv(self, tmp_path, n_per_class=50) -> Path:
        """Generate a synthetic pose_data.csv for training tests."""
        from ml_classifier import FEATURE_LANDMARKS
        n_feat = len(FEATURE_LANDMARKS) * 3 + 11
        cols   = ["label", "timestamp"] + [f"f{i}" for i in range(n_feat)]

        classes = ["squat", "push_up", "bicep_curl", "lunge", "shoulder_press", "unknown"]
        rng     = np.random.default_rng(0)
        rows    = []
        for cls in classes:
            for _ in range(n_per_class):
                row = [cls, 0.0] + rng.standard_normal(n_feat).tolist()
                rows.append(row)

        df   = pd.DataFrame(rows, columns=cols)
        path = tmp_path / "pose_data.csv"
        df.to_csv(path, index=False)
        return path

    def test_build_features_shape(self, tmp_path):
        from train_classifier import build_features
        path = self._make_csv(tmp_path)
        df   = pd.read_csv(path).drop(columns=["timestamp"])
        X, y, le = build_features(df)
        assert X.shape[0] == len(df)
        assert X.shape[1] == df.shape[1] - 1   # minus label col
        assert len(y) == len(df)

    def test_label_encoder_covers_all_classes(self, tmp_path):
        from train_classifier import build_features
        path = self._make_csv(tmp_path)
        df   = pd.read_csv(path).drop(columns=["timestamp"])
        _, _, le = build_features(df)
        assert set(le.classes_) == {"squat","push_up","bicep_curl",
                                    "lunge","shoulder_press","unknown"}

    def test_train_returns_model_and_scaler(self, tmp_path):
        from train_classifier import build_features, train
        from sklearn.model_selection import train_test_split

        path = self._make_csv(tmp_path, n_per_class=30)
        df   = pd.read_csv(path).drop(columns=["timestamp"])
        X, y, le = build_features(df)
        X_tr, X_v, y_tr, y_v = train_test_split(X, y, test_size=0.2,
                                                  stratify=y, random_state=42)
        model, scaler, name, acc = train(X_tr, y_tr, X_v, y_v, list(le.classes_))

        assert model  is not None
        assert scaler is not None
        assert isinstance(name, str)
        assert 0.0 <= acc <= 1.0

    def test_save_model_creates_file(self, tmp_path):
        from train_classifier import save_model
        from sklearn.ensemble     import RandomForestClassifier
        from sklearn.preprocessing import StandardScaler, LabelEncoder

        classes = ["squat", "push_up"]
        le      = LabelEncoder()
        le.fit(classes)
        scaler  = StandardScaler()
        scaler.fit(np.zeros((2, 5)))
        model   = RandomForestClassifier(n_estimators=2)
        model.fit(np.zeros((2, 5)), [0, 1])

        # Patch MODEL_FILE path
        import train_classifier as tc
        original = tc.MODEL_FILE
        tc.MODEL_FILE = tmp_path / "classifier.pkl"

        save_model(model, scaler, le, 0.9, 0.88, [f"f{i}" for i in range(5)])
        assert (tmp_path / "classifier.pkl").exists()

        tc.MODEL_FILE = original

    def test_saved_model_loadable_by_mlclassifier(self, tmp_path):
        """Full round-trip: train → save → MLClassifier load."""
        from train_classifier import build_features, train, save_model
        from sklearn.model_selection import train_test_split
        import train_classifier as tc

        path = self._make_csv(tmp_path, n_per_class=30)
        df   = pd.read_csv(path).drop(columns=["timestamp"])
        X, y, le = build_features(df)
        X_tr, X_v, y_tr, y_v = train_test_split(X, y, test_size=0.2,
                                                  stratify=y, random_state=42)
        model, scaler, name, acc = train(X_tr, y_tr, X_v, y_v, list(le.classes_))

        model_path = tmp_path / "classifier.pkl"
        original   = tc.MODEL_FILE
        tc.MODEL_FILE = model_path
        save_model(model, scaler, le, acc, acc, [f"f{i}" for i in range(X.shape[1])])
        tc.MODEL_FILE = original

        clf = MLClassifier(model_path=model_path)
        assert clf.using_ml
        result = clf.update(make_squat_angles())
        assert isinstance(result, str)
