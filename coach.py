"""
Module 4a — Adaptive Coach
----------------------------
Responsibilities:
  - Listen to fatigue state + form violations after each rep
  - Make real-time workout decisions: reduce reps, force rest, swap exercise
  - Maintain mistake memory: track recurring form errors per exercise
  - Generate corrective drills for next session based on mistake history
  - Export: Coach class

Decision logic:
  After each rep, the coach receives:
    - FatigueReport   from FatigueDetector
    - list[str]       rule_ids that fired this rep  (from FormChecker)
    - RepState        current rep/set progress      (from RepCounter)

  It emits a CoachAction telling the app what to do next.
"""

import time
from dataclasses import dataclass, field
from typing import Optional
from fatigue_detector import FatigueReport
from rep_counter import RepState


# ─── Action types ──────────────────────────────────────────────────────────────

ACTIONS = {
    "continue":         "Keep going",
    "reduce_reps":      "Reducing target reps due to fatigue",
    "force_rest":       "Rest now — fatigue too high",
    "stop_set":         "Stopping set — unsafe form detected",
    "swap_exercise":    "Switching to easier variation",
    "corrective_drill": "Starting corrective drill",
}


# ─── Data structures ───────────────────────────────────────────────────────────

@dataclass
class CoachAction:
    action:         str
    message:        str
    new_rep_target: Optional[int] = None
    rest_seconds:   Optional[int] = None
    drill:          Optional[str] = None


@dataclass
class MistakeRecord:
    exercise:   str
    rule_id:    str
    message:    str
    count:      int   = 0
    total_reps: int   = 0
    last_seen:  float = field(default_factory=time.time)

    @property
    def rate(self) -> float:
        return self.count / max(self.total_reps, 1)

    @property
    def is_recurring(self) -> bool:
        return self.rate >= 0.40 and self.count >= 3


# ─── Corrective drills library ────────────────────────────────────────────────

CORRECTIVE_DRILLS: dict[str, dict] = {
    "squat_depth": {
        "name": "Box squat hold",
        "desc": "Squat to a box or chair, hold 2s at bottom. 3x8.",
    },
    "squat_back_lean": {
        "name": "Goblet squat",
        "desc": "Hold a light weight at chest, stay upright. 3x10.",
    },
    "squat_knee_cave": {
        "name": "Banded squat",
        "desc": "Place band above knees, drive knees out. 3x12.",
    },
    "pushup_depth": {
        "name": "Slow negative push-up",
        "desc": "Lower for 4 counts, pause at bottom, push up fast. 3x6.",
    },
    "pushup_hips_sagging": {
        "name": "Plank hold",
        "desc": "30s dead plank, focus on straight-body alignment. 3 sets.",
    },
    "curl_elbow_swing": {
        "name": "Wall curl",
        "desc": "Back against wall, curl without elbows leaving body. 3x10.",
    },
    "curl_full_extension": {
        "name": "Slow eccentric curl",
        "desc": "Take 3s to fully lower the weight each rep. 3x8.",
    },
    "lunge_forward_lean": {
        "name": "Reverse lunge",
        "desc": "Step back instead of forward — easier to stay upright. 3x10 each side.",
    },
    "press_back_arch": {
        "name": "Seated shoulder press",
        "desc": "Press seated with back supported to eliminate arch. 3x10.",
    },
}


# ─── Coach class ──────────────────────────────────────────────────────────────

class Coach:
    """
    Adaptive coaching engine. Feed it rep results, it tells you what to do.

    Usage:
        coach = Coach()

        # After every rep:
        action = coach.on_rep(fatigue_report, fired_rules, rep_state, exercise)
        if action.action != "continue":
            counter.override_target(action.new_rep_target)

        # At session end — persist mistake memory to DB:
        summary = coach.mistake_summary()

        # At next session start — get drills:
        drills = coach.session_start_drills()
    """

    FATIGUE_REP_THRESHOLD = 2
    REP_REDUCTION         = 2
    MIN_REP_TARGET        = 4
    UNSAFE_STOP_THRESHOLD = 1

    def __init__(self):
        self.mistake_memory: dict[str, MistakeRecord] = {}
        self._fatigue_streak = 0
        self._unsafe_streak  = 0
        self._set_rep_count  = 0
        self._action_log: list[dict] = []

    # ── Main rep hook ─────────────────────────────────────────────────────────

    def on_rep(
        self,
        fatigue_report: Optional[FatigueReport],
        fired_rules:    list[str],
        rep_state:      RepState,
        exercise:       str,
    ) -> CoachAction:
        """Call after every rep. Returns CoachAction for the app to act on."""
        self._set_rep_count += 1
        self._update_mistakes(exercise, fired_rules)

        # Update fatigue streaks
        if fatigue_report:
            if fatigue_report.is_unsafe:
                self._unsafe_streak  += 1
                self._fatigue_streak  = 0
            elif fatigue_report.is_fatiguing:
                self._fatigue_streak += 1
                self._unsafe_streak   = 0
            else:
                self._fatigue_streak  = 0
                self._unsafe_streak   = 0

        # ── Decision tree ──

        # 1. Stop set immediately on unsafe
        if self._unsafe_streak >= self.UNSAFE_STOP_THRESHOLD:
            action = CoachAction(
                action="stop_set",
                message="Stopping set — form has broken down. Rest 90s.",
                rest_seconds=90,
            )
            self._log(action, exercise, rep_state.reps)
            return action

        # 2. Reduce rep target if consistently fatiguing
        if self._fatigue_streak >= self.FATIGUE_REP_THRESHOLD:
            new_target = max(
                self.MIN_REP_TARGET,
                rep_state.target_reps - self.REP_REDUCTION,
            )
            if new_target < rep_state.target_reps:
                self._fatigue_streak = 0
                action = CoachAction(
                    action="reduce_reps",
                    message=f"Fatigue detected — dropping target to {new_target} reps",
                    new_rep_target=new_target,
                )
                self._log(action, exercise, rep_state.reps)
                return action

        # 3. Suggest extra rest if fatiguing and near set end
        reps_remaining = rep_state.target_reps - rep_state.reps
        if fatigue_report and fatigue_report.is_fatiguing and reps_remaining <= 2:
            action = CoachAction(
                action="force_rest",
                message="Finish this set then take an extra 30s rest.",
                rest_seconds=30,
            )
            self._log(action, exercise, rep_state.reps)
            return action

        return CoachAction(action="continue", message="Keep going")

    def on_set_complete(self, exercise: str) -> CoachAction:
        """Call when a set finishes. Resets streaks, checks for corrective drills."""
        self._fatigue_streak = 0
        self._unsafe_streak  = 0
        self._set_rep_count  = 0

        top = self._top_mistake_for(exercise)
        if top and top.is_recurring:
            drill = CORRECTIVE_DRILLS.get(top.rule_id)
            if drill:
                return CoachAction(
                    action="corrective_drill",
                    message=f"Recurring error: {top.message[:50]}",
                    drill=top.rule_id,
                )

        return CoachAction(action="continue", message="Good set — rest up")

    # ── Session drills ────────────────────────────────────────────────────────

    def session_start_drills(self) -> list[dict]:
        """
        Returns drills to show at the start of the NEXT session,
        based on recurring mistakes from mistake memory.
        """
        drills = []
        for rec in self.mistake_memory.values():
            if rec.is_recurring and rec.rule_id in CORRECTIVE_DRILLS:
                info = CORRECTIVE_DRILLS[rec.rule_id]
                drills.append({
                    "rule_id":  rec.rule_id,
                    "exercise": rec.exercise,
                    "name":     info["name"],
                    "desc":     info["desc"],
                    "rate_pct": round(rec.rate * 100, 1),
                    "count":    rec.count,
                })
        drills.sort(key=lambda d: d["rate_pct"], reverse=True)
        return drills

    # ── Mistake memory ────────────────────────────────────────────────────────

    def _update_mistakes(self, exercise: str, fired_rules: list[str]):
        from form_rules import FORM_RULES
        if exercise in FORM_RULES:
            for rule in FORM_RULES[exercise]:
                key = f"{exercise}:{rule['rule_id']}"
                if key not in self.mistake_memory:
                    self.mistake_memory[key] = MistakeRecord(
                        exercise=exercise,
                        rule_id=rule["rule_id"],
                        message=rule["message"],
                    )
                self.mistake_memory[key].total_reps += 1

        for rule_id in fired_rules:
            key = f"{exercise}:{rule_id}"
            if key in self.mistake_memory:
                self.mistake_memory[key].count    += 1
                self.mistake_memory[key].last_seen = time.time()

    def _top_mistake_for(self, exercise: str) -> Optional[MistakeRecord]:
        candidates = [
            r for r in self.mistake_memory.values()
            if r.exercise == exercise and r.count > 0
        ]
        return max(candidates, key=lambda r: r.rate) if candidates else None

    def _log(self, action: CoachAction, exercise: str, rep: int):
        self._action_log.append({
            "time": time.time(), "exercise": exercise,
            "rep": rep, "action": action.action, "message": action.message,
        })

    # ── Summaries ─────────────────────────────────────────────────────────────

    def mistake_summary(self) -> list[dict]:
        return [
            {
                "exercise":   r.exercise,
                "rule_id":    r.rule_id,
                "message":    r.message,
                "count":      r.count,
                "total_reps": r.total_reps,
                "rate_pct":   round(r.rate * 100, 1),
                "recurring":  r.is_recurring,
            }
            for r in self.mistake_memory.values() if r.count > 0
        ]

    def action_log(self) -> list[dict]:
        return list(self._action_log)

    def reset_session(self):
        """Keep mistake memory, reset per-session counters."""
        self._fatigue_streak = 0
        self._unsafe_streak  = 0
        self._set_rep_count  = 0

    def reset_all(self):
        self.mistake_memory = {}
        self._action_log    = []
        self.reset_session()
