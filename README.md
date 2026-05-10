# AI Fitness Trainer

A real-time AI-powered fitness tracker with pose estimation, rep counting,
form correction, fatigue detection, adaptive coaching, ML exercise classification,
full error handling, and a session analytics dashboard.

---

## Project structure

```
ai_fitness_trainer/
│
├── pose_engine.py           # Module 1 — webcam + MediaPipe + joint angles
├── rep_counter.py           # Module 2 — rep counting per exercise
├── exercise_classifier.py   # Module 2 — rule-based exercise auto-detector (fallback)
├── form_rules.py            # Module 3 — per-exercise form violation rules
├── fatigue_detector.py      # Module 3 — rep-level fatigue signal analyser
├── coach.py                 # Module 4 — adaptive coaching + mistake memory
├── database.py              # Module 4 — SQLite persistence layer
├── error_handling.py        # SafeCamera, SafeDB, SafePoseEngine, decorators
├── ml_classifier.py         # ML-based exercise classifier (drop-in replacement)
├── collect_data.py          # Data collection script for ML training
├── train_classifier.py      # Training pipeline (RandomForest / MLP / GBM)
├── app.py                   # Module 5 — Streamlit analytics dashboard
│
├── demo_module4.py          # ← MAIN WORKOUT RUNNER (use this during training)
│
├── demo_module2.py          # Standalone demo: rep counter + overlay
├── demo_module3.py          # Standalone demo: form + fatigue
│
├── tests/
│   ├── test_all.py              # 69 tests — core modules
│   ├── test_error_handling.py   # 53 tests — error handling
│   └── test_ml_classifier.py    # 35 tests — ML pipeline
│
├── requirements.txt
├── README.md
│
└── data/                    # auto-created on first run
    ├── workout_history.db   # SQLite session history
    ├── pose_data.csv        # collected training frames
    └── classifier.pkl       # trained ML model bundle
```

---

## Quick start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run tests (no webcam needed)
pytest tests/ -v

# 3. Do a workout
python demo_module4.py

# 4. Review session in dashboard
streamlit run app.py
```

---

## Keyboard controls — demo_module4.py

| Key | Action |
|-----|--------|
| Q | Quit and save session |
| SPACE | Skip rest timer / dismiss drill card |
| R | Reset current set |
| A | Toggle auto-detect on/off |
| 1 | Force exercise: squat |
| 2 | Force exercise: push_up |
| 3 | Force exercise: bicep_curl |
| 4 | Force exercise: lunge |
| 5 | Force exercise: shoulder_press |

---

## Training the ML classifier

The app ships with a rule-based classifier that works out of the box.
To upgrade to the trained ML classifier:

### Step 1 — Collect training data
```bash
python collect_data.py
```
- Keys `1–6` to pick label, `SPACE` to record, `Q` to quit
- Target: **300+ frames per class**
- Takes ~15 minutes across all 6 classes (squat, push_up, bicep_curl, lunge, shoulder_press, unknown)
- Appends to `data/pose_data.csv` — collect across multiple sessions

### Step 2 — Train
```bash
python train_classifier.py
```
- Trains RandomForest, MLP, and GradientBoosting
- Picks best model by validation accuracy
- Prints classification report + confusion matrix
- Saves `data/classifier.pkl`

### Step 3 — Use it
In `demo_module4.py`, change one import:
```python
# Before:
from exercise_classifier import ExerciseClassifier

# After:
from ml_classifier import MLClassifier as ExerciseClassifier
```
The API is identical. If `data/classifier.pkl` is missing, `MLClassifier`
automatically falls back to the rule-based classifier — the app always works.

---

## Architecture

```
Webcam
  └─ SafeCamera              — frame capture with dropped-frame recovery
       └─ SafePoseEngine     — MediaPipe wrapper, never crashes main loop
            ├─ Keypoints     — 33 landmark coordinates
            └─ JointAngles   — 10 computed joint angles
                 ├─ RepCounter          — angle threshold → rep/set counting
                 ├─ MLClassifier        — trained model → exercise label
                 ├─ FormChecker         — rule-based → form violations
                 └─ FatigueDetector     — rep-level signals → fatigue state
                      └─ Coach          — decisions → reduce reps / rest / drill
                           └─ SafeDB   — SQLite → persistent history
```

### How fatigue detection works

After each rep, three signals are compared to a baseline (first 3 reps):

| Signal | Fatiguing threshold | Unsafe threshold |
|--------|--------------------|--------------------|
| Rep duration (speed) | +25% slower | +45% slower |
| Range of motion | −15% smaller | −30% smaller |
| Angle std deviation | 1.5× baseline | 2.5× baseline |

- **2+ signals degraded** → state = `fatiguing` → reduce rep target
- **All 3 degraded badly** → state = `unsafe` → stop set, force rest

### How mistake memory works

Every form violation is tracked per `exercise:rule_id`. If an error appears
in ≥40% of reps across ≥3 reps, it's flagged as **recurring**. Recurring
mistakes trigger corrective drills and persist in SQLite across sessions —
so the coach remembers your weak points every time you open the app.

---

## Error handling

| Component | Failure mode | Recovery |
|-----------|-------------|----------|
| `SafeCamera` | Frame dropped | Skip frame, continue |
| `SafeCamera` | Camera disconnects | Auto-reopen (3 attempts) |
| `SafeCamera` | Unrecoverable | Raise `CameraError` with clear message |
| `SafePoseEngine` | Bad frame / MediaPipe crash | Return `(None, None, frame)` |
| `SafeDB` | Write fails | Log warning, no-op (workout continues) |
| `SafeDB` | DB unavailable at startup | Show "DB offline" badge, run without persistence |
| `graceful_shutdown` | Ctrl+C | Save session, release resources, clean exit |
| `graceful_shutdown` | Unexpected crash | Same — session always saved |
| `MLClassifier` | Model file missing | Auto-fallback to rule-based classifier |
| `MLClassifier` | Corrupt model | Auto-fallback to rule-based classifier |

All logs written to `logs/fitness_trainer.log`.

---

## Dashboard pages — app.py

| Page | What you see |
|------|-------------|
| Overview | Form score trend over sessions, recent sessions table |
| Session detail | Per-set table, rep speed/ROM bar charts, fatigue heatmap |
| Form analysis | Form score scatter per set, mistake frequency bars |
| Fatigue trends | State donut, 3-signal line chart, set×rep heatmap |
| Drills | Corrective drill cards for recurring mistakes |

---

## Test suite

```bash
pytest tests/ -v
```

| File | Tests | Covers |
|------|-------|--------|
| `test_all.py` | 69 | get_angle, RepCounter, ExerciseClassifier, FormChecker, FatigueDetector, Coach, WorkoutDB |
| `test_error_handling.py` | 53 | safe_call, retry, SafeDB, SafePoseEngine, graceful_shutdown, validators |
| `test_ml_classifier.py` | 35 | Feature extraction, MLClassifier fallback + ML path, training pipeline |
| **Total** | **157** | |

All tests run without a webcam or GPU. MediaPipe is mocked where needed.

---

## Tuning angle thresholds

If reps aren't counting reliably, print the live angle during your movement:

```python
# In demo_module4.py, inside the frame loop:
print(f"{exercise} angle: {counter.current_angle:.1f}°")
```

Then adjust `down_thresh` and `up_thresh` in `rep_counter.py → EXERCISE_CONFIG`
to match where your angles actually land at the top and bottom of the movement.

---

## Extending the project

**Add a new exercise:**
1. Add entry to `EXERCISE_CONFIG` in `rep_counter.py`
2. Add form rules to `FORM_RULES` in `form_rules.py`
3. Add corrective drill to `CORRECTIVE_DRILLS` in `coach.py`
4. Add signature to `EXERCISE_SIGNATURES` in `exercise_classifier.py`
5. Collect data with `collect_data.py` and retrain

**Add voice feedback:**
```python
import pyttsx3
engine = pyttsx3.init()
engine.say(form_report.worst_message)
engine.runAndWait()
```

**Add a new user profile:**
Each user gets their own `WorkoutDB` path:
```python
db = SafeDB(path=Path(f"data/{username}.db"))
```
