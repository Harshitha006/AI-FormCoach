"""
Module 3a — Form Rules Engine
-------------------------------
Responsibilities:
  - Check joint angles against per-exercise form rules every frame
  - Return a list of active form violations with severity
  - Track repeated violations across reps for mistake memory (Module 4)
  - Export: FormChecker class

Severity levels:
  "warn"   — minor deviation, show yellow text
  "error"  — significant deviation, show red text, log to mistake memory
"""

from dataclasses import dataclass, field
from typing import Optional
from pose_engine import JointAngles


# ─── Data structures ───────────────────────────────────────────────────────────

@dataclass
class FormViolation:
    rule_id: str           # e.g. "squat_depth", "back_straight"
    message: str           # human-readable cue: "Go deeper", "Keep back straight"
    severity: str          # "warn" or "error"
    angle_val: float       # the angle that triggered it
    joint: str             # which joint


@dataclass
class FormReport:
    violations: list[FormViolation] = field(default_factory=list)
    is_clean: bool = True

    @property
    def errors(self):
        return [v for v in self.violations if v.severity == "error"]

    @property
    def warnings(self):
        return [v for v in self.violations if v.severity == "warn"]

    @property
    def worst_message(self) -> Optional[str]:
        if self.errors:
            return self.errors[0].message
        if self.warnings:
            return self.warnings[0].message
        return None


# ─── Form rule definitions ─────────────────────────────────────────────────────
# Each rule is a dict:
#   joint        : JointAngles field name
#   condition    : "below" | "above" | "range"
#   threshold    : float (for below/above) or (min, max) for range
#   message      : cue to show the user
#   severity     : "warn" | "error"
#   rule_id      : unique string identifier

FORM_RULES: dict[str, list[dict]] = {

    "squat": [
        {
            "rule_id": "squat_depth",
            "joint": "left_knee",
            "condition": "above",
            "threshold": 110,           # knee never gets to 90° — too shallow
            "message": "Go deeper — aim for parallel",
            "severity": "warn",
        },
        {
            "rule_id": "squat_depth_right",
            "joint": "right_knee",
            "condition": "above",
            "threshold": 110,
            "message": "Go deeper — aim for parallel",
            "severity": "warn",
        },
        {
            "rule_id": "squat_back_lean",
            "joint": "back_angle",
            "condition": "below",
            "threshold": 50,            # excessive forward lean
            "message": "Keep your chest up — back leaning too far forward",
            "severity": "error",
        },
        {
            "rule_id": "squat_knee_cave",
            "joint": "left_hip",
            "condition": "below",
            "threshold": 60,
            "message": "Drive knees out — hip angle collapsing",
            "severity": "error",
        },
    ],

    "push_up": [
        {
            "rule_id": "pushup_depth",
            "joint": "left_elbow",
            "condition": "above",
            "threshold": 110,           # elbows not bending enough
            "message": "Lower your chest — elbows should reach 90°",
            "severity": "warn",
        },
        {
            "rule_id": "pushup_depth_right",
            "joint": "right_elbow",
            "condition": "above",
            "threshold": 110,
            "message": "Lower your chest — elbows should reach 90°",
            "severity": "warn",
        },
        {
            "rule_id": "pushup_hips_sagging",
            "joint": "back_angle",
            "condition": "below",
            "threshold": 155,           # hips drooping
            "message": "Keep hips level — body should be a straight line",
            "severity": "error",
        },
        {
            "rule_id": "pushup_hips_raised",
            "joint": "back_angle",
            "condition": "above",
            "threshold": 175,
            "message": "Lower your hips — don't pike up",
            "severity": "warn",
        },
    ],

    "bicep_curl": [
        {
            "rule_id": "curl_full_extension",
            "joint": "right_elbow",
            "condition": "below",
            "threshold": 140,           # not fully extending at bottom
            "message": "Fully extend your arm at the bottom",
            "severity": "warn",
        },
        {
            "rule_id": "curl_elbow_swing",
            "joint": "right_shoulder",
            "condition": "above",
            "threshold": 40,            # shoulder moving = swinging
            "message": "Keep elbow still — don't swing your shoulder",
            "severity": "error",
        },
        {
            "rule_id": "curl_full_curl",
            "joint": "right_elbow",
            "condition": "above",
            "threshold": 60,            # not curling all the way up
            "message": "Curl all the way up — squeeze at the top",
            "severity": "warn",
        },
    ],

    "lunge": [
        {
            "rule_id": "lunge_depth",
            "joint": "left_knee",
            "condition": "above",
            "threshold": 110,
            "message": "Lunge deeper — front knee should reach 90°",
            "severity": "warn",
        },
        {
            "rule_id": "lunge_forward_lean",
            "joint": "back_angle",
            "condition": "below",
            "threshold": 70,
            "message": "Keep torso upright — don't lean forward",
            "severity": "error",
        },
        {
            "rule_id": "lunge_knee_over_toe",
            "joint": "left_knee",
            "condition": "below",
            "threshold": 70,            # knee going past toes
            "message": "Don't let knee go past your toes",
            "severity": "warn",
        },
    ],

    "shoulder_press": [
        {
            "rule_id": "press_depth",
            "joint": "left_elbow",
            "condition": "above",
            "threshold": 100,
            "message": "Lower the bar to shoulder level before pressing",
            "severity": "warn",
        },
        {
            "rule_id": "press_depth_right",
            "joint": "right_elbow",
            "condition": "above",
            "threshold": 100,
            "message": "Lower the bar to shoulder level before pressing",
            "severity": "warn",
        },
        {
            "rule_id": "press_back_arch",
            "joint": "back_angle",
            "condition": "below",
            "threshold": 155,
            "message": "Don't arch your back — brace your core",
            "severity": "error",
        },
    ],
}


# ─── FormChecker class ─────────────────────────────────────────────────────────

class FormChecker:
    """
    Checks joint angles against per-exercise form rules each frame.

    Usage:
        checker = FormChecker()
        report = checker.check(angles, exercise="squat")
        if report.worst_message:
            print(report.worst_message)

    Tracks violation frequency per rule_id for mistake memory (Module 4).
    """

    def __init__(self):
        self.violation_counts: dict[str, int] = {}   # rule_id → total count
        self.rep_violations:   list[str]       = []   # rule_ids fired this rep
        self._frame_counts:    dict[str, int]  = {}   # rule_id → frames this set

    def check(self, angles: Optional[JointAngles], exercise: str) -> FormReport:
        """
        Evaluate all rules for the given exercise against current angles.
        Returns a FormReport with any active violations.
        """
        if angles is None or exercise not in FORM_RULES:
            return FormReport(violations=[], is_clean=True)

        rules = FORM_RULES[exercise]
        violations: list[FormViolation] = []

        for rule in rules:
            val = getattr(angles, rule["joint"], None)
            if val is None:
                continue

            triggered = False
            if rule["condition"] == "above" and val > rule["threshold"]:
                triggered = True
            elif rule["condition"] == "below" and val < rule["threshold"]:
                triggered = True
            elif rule["condition"] == "range":
                lo, hi = rule["threshold"]
                triggered = not (lo <= val <= hi)

            if triggered:
                rid = rule["rule_id"]
                violations.append(FormViolation(
                    rule_id=rid,
                    message=rule["message"],
                    severity=rule["severity"],
                    angle_val=round(val, 1),
                    joint=rule["joint"],
                ))
                # Track frequency
                self.violation_counts[rid] = self.violation_counts.get(rid, 0) + 1
                self._frame_counts[rid]    = self._frame_counts.get(rid, 0) + 1
                if rid not in self.rep_violations:
                    self.rep_violations.append(rid)

        # Sort: errors first, then warnings
        violations.sort(key=lambda v: 0 if v.severity == "error" else 1)
        return FormReport(violations=violations, is_clean=len(violations) == 0)

    def on_rep_complete(self) -> list[str]:
        """
        Call at the end of each rep. Returns rule_ids that fired during this rep.
        Clears the per-rep buffer.
        """
        fired = list(self.rep_violations)
        self.rep_violations.clear()
        return fired

    def top_mistakes(self, n: int = 3) -> list[tuple[str, int]]:
        """Return top N most frequent violation rule_ids and their counts."""
        sorted_violations = sorted(
            self.violation_counts.items(),
            key=lambda x: x[1],
            reverse=True,
        )
        return sorted_violations[:n]

    def reset_set(self):
        """Reset per-set frame counts. Call between sets."""
        self._frame_counts.clear()
        self.rep_violations.clear()
