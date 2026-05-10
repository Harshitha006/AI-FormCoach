"""
train_classifier.py — Exercise Classifier Training
----------------------------------------------------
Trains a scikit-learn classifier on the pose keypoint CSV collected
by collect_data.py. Saves the trained model to data/classifier.pkl.

Pipeline:
  1. Load data/pose_data.csv
  2. Class balance check + warn if any class has < 100 frames
  3. Train/val split (80/20 stratified)
  4. Feature scaling (StandardScaler)
  5. Train RandomForest + MLP, pick the better one by val accuracy
  6. Cross-validation (5-fold) on the winner
  7. Print classification report + confusion matrix
  8. Save model + scaler + label encoder to data/classifier.pkl

Run:
    pip install scikit-learn pandas
    python train_classifier.py

Output:
    data/classifier.pkl   — model bundle (load with MLClassifier)
"""

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble        import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network  import MLPClassifier
from sklearn.preprocessing   import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics         import classification_report, confusion_matrix
from sklearn.pipeline        import Pipeline

DATA_FILE  = Path("data/pose_data.csv")
MODEL_FILE = Path("data/classifier.pkl")
MIN_FRAMES = 100   # warn if any class has fewer than this


# ─── Load & validate ──────────────────────────────────────────────────────────

def load_data():
    if not DATA_FILE.exists():
        print(f"ERROR: {DATA_FILE} not found.")
        print("Run collect_data.py first to record training data.")
        sys.exit(1)

    df = pd.read_csv(DATA_FILE)
    print(f"Loaded {len(df)} frames from {DATA_FILE}")

    # Drop timestamp column
    if "timestamp" in df.columns:
        df = df.drop(columns=["timestamp"])

    # Check for missing values
    n_missing = df.isnull().sum().sum()
    if n_missing:
        print(f"WARNING: {n_missing} missing values — filling with 0")
        df = df.fillna(0.0)

    # Class distribution
    counts = df["label"].value_counts()
    print("\nFrame counts per class:")
    for label, count in counts.items():
        status = "✓" if count >= MIN_FRAMES else f"⚠  need {MIN_FRAMES - count} more"
        print(f"  {label:>15s}: {count:4d}  {status}")

    small = counts[counts < MIN_FRAMES]
    if not small.empty:
        print(f"\nWARNING: Classes with < {MIN_FRAMES} frames may underperform:")
        for label in small.index:
            print(f"  → {label} ({small[label]} frames)")
        ans = input("\nContinue anyway? [y/N] ").strip().lower()
        if ans != "y":
            sys.exit(0)

    return df


# ─── Feature engineering ──────────────────────────────────────────────────────

def build_features(df: pd.DataFrame):
    """
    Separate labels from features.
    Optionally add derived features (angle ratios, symmetry scores).
    """
    label_col = "label"
    X = df.drop(columns=[label_col]).values.astype(np.float32)
    y = df[label_col].values

    # Encode labels to integers
    le = LabelEncoder()
    y  = le.fit_transform(y)

    print(f"\nFeature matrix: {X.shape[0]} samples × {X.shape[1]} features")
    print(f"Classes: {list(le.classes_)}")

    return X, y, le


# ─── Train & evaluate ─────────────────────────────────────────────────────────

def train(X_train, y_train, X_val, y_val, label_names):
    """Train multiple models, return the best one."""

    candidates = {
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            min_samples_split=4,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "MLP": MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            max_iter=500,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=42,
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.1,
            random_state=42,
        ),
    }

    scaler  = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s   = scaler.transform(X_val)

    best_name  = None
    best_score = -1.0
    best_model = None

    print("\n── Training candidates ──────────────────────────────")
    for name, model in candidates.items():
        model.fit(X_train_s, y_train)
        acc = model.score(X_val_s, y_val)
        print(f"  {name:>20s}  val accuracy: {acc:.4f}")
        if acc > best_score:
            best_score = acc
            best_name  = name
            best_model = model

    print(f"\nWinner: {best_name}  ({best_score:.4f})")
    return best_model, scaler, best_name, best_score


def evaluate(model, scaler, X_val, y_val, le, model_name):
    X_s   = scaler.transform(X_val)
    y_pred = model.predict(X_s)

    print(f"\n── Classification report ({model_name}) ────────────────")
    print(classification_report(y_val, y_pred, target_names=le.classes_))

    print("── Confusion matrix ─────────────────────────────────")
    cm     = confusion_matrix(y_val, y_pred)
    labels = le.classes_
    width  = max(len(l) for l in labels) + 2

    # Header
    print(" " * (width + 2) + "  ".join(f"{l:>{width}}" for l in labels))
    for i, row in enumerate(cm):
        cells = "  ".join(f"{v:>{width}}" for v in row)
        print(f"{labels[i]:>{width}}  {cells}")


def cross_validate(model, scaler, X, y, le):
    pipe = Pipeline([("scale", scaler), ("clf", model)])
    cv   = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
    print(f"\n── 5-fold cross-validation ──────────────────────────")
    print(f"  Accuracy: {scores.mean():.4f} ± {scores.std():.4f}")
    print(f"  Folds:    {[round(s, 4) for s in scores]}")
    return scores.mean()


# ─── Save model bundle ────────────────────────────────────────────────────────

def save_model(model, scaler, le, val_accuracy, cv_accuracy, feature_cols):
    MODEL_FILE.parent.mkdir(exist_ok=True)
    bundle = {
        "model":        model,
        "scaler":       scaler,
        "label_encoder": le,
        "classes":      list(le.classes_),
        "feature_cols": feature_cols,
        "val_accuracy": round(val_accuracy, 4),
        "cv_accuracy":  round(cv_accuracy, 4),
    }
    with open(MODEL_FILE, "wb") as f:
        pickle.dump(bundle, f)

    size_kb = MODEL_FILE.stat().st_size // 1024
    print(f"\nModel saved to {MODEL_FILE}  ({size_kb} KB)")
    print(f"  val_accuracy: {val_accuracy:.4f}")
    print(f"  cv_accuracy:  {cv_accuracy:.4f}")
    print(f"  classes:      {list(le.classes_)}")


# ─── Entry point ──────────────────────────────────────────────────────────────

def main():
    print("═" * 55)
    print("  Exercise Classifier — Training")
    print("═" * 55)

    df       = load_data()
    X, y, le = build_features(df)

    # Get feature column names (everything except label)
    feature_cols = [c for c in df.columns if c != "label"]

    # Stratified split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"\nTrain: {len(X_train)}  Val: {len(X_val)}")

    # Train
    model, scaler, model_name, val_acc = train(
        X_train, y_train, X_val, y_val, list(le.classes_)
    )

    # Evaluate on val set
    evaluate(model, scaler, X_val, y_val, le, model_name)

    # Cross-validate on full dataset
    cv_acc = cross_validate(model, scaler, X, y, le)

    # Save
    save_model(model, scaler, le, val_acc, cv_acc, feature_cols)

    print("\nDone. Run the app to use the new classifier.")


if __name__ == "__main__":
    main()
