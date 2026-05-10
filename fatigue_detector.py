"""
Module 3b — Fatigue Detector
------------------------------
Responsibilities:
  - Analyse the last N reps for signs of fatigue
  - Track three signals: rep speed, range of motion (ROM), angle stability
  - Emit a fatigue state: "fresh", "fatiguing", "unsafe"
  - Export: FatigueDetector class

How it works:
  After each rep completes, we record a RepSnapshot (duration, ROM, stability).
  We compare the latest snapshot against the rolling baseline (first 3 reps).
  If 2+ signals degrade simultaneously → "fatiguing".
  If all 3 degrade significantly → "unsafe".

Designed to receive data from RepCounter.state.angle_history.
"""

import time
import numpy as np
from dataclasses import dataclass, field
from typing import Optional


# ─── Constants ─────────────────────────────────────────────────────────────────

WINDOW_SIZE        = 5     # number of recent reps to analyse
BASELINE_REPS      = 3     # first N reps used to establish baseline
SPEED_DROP_WARN    = 0.25  # 25% slower than baseline → warn
SPEED_DROP_UNSAFE  = 0.45  # 45% slower → unsafe
ROM_DROP_WARN      = 0.15  # 15% ROM reduction → warn
ROM_DROP_UNSAFE    = 0.30  # 30% ROM reduction → unsafe
STABILITY_WARN     = 1.5   # std dev 1.5× baseline → warn
STABILITY_UNSAFE   = 2.5   # std dev 2.5× baseline → unsafe


# ─── Data structures ───────────────────────────────────────────────────────────

@dataclass
class RepSnapshot:
    """Summary metrics for a single completed rep."""
    rep_number:  int
    duration:    float          # seconds
    rom:         float          # range of motion in degrees (max - min angle)
    stability:   float          # std dev of angles during the rep
    timestamp:   float = field(default_factory=time.time)


@dataclass
class FatigueReport:
    state:           str                    # "fresh", "fatiguing", "unsafe"
    speed_drop:      Optional[float]        # fraction drop vs baseline (0–1)
    rom_drop:        Optional[float]
    stability_ratio: Optional[float]        # current_std / baseline_std
    signals_fired:   list[str]             # which signals degraded
    message:         str                    # human-readable cue

    @property
    def is_fresh(self):     return self.state == "fresh"
    @property
    def is_fatiguing(self): return self.state == "fatiguing"
    @property
    def is_unsafe(self):    return self.state == "unsafe"


# ─── FatigueDetector class ─────────────────────────────────────────────────────

class FatigueDetector:
    """
    Analyses rep-level metrics to detect fatigue.

    Usage:
        detector = FatigueDetector()

        # At the START of each rep, call begin_rep()
        detector.begin_rep(current_angle)

        # Every frame during the rep, call update()
        detector.update(current_angle)

        # When rep COMPLETES, call end_rep() to get a FatigueReport
        report = detector.end_rep(rep_number)
        print(report.state, report.message)
    """

    def __init__(self):
        self._snapshots:    list[RepSnapshot] = []
        self._baseline:     Optional[dict]    = None
        self._rep_angles:   list[float]       = []
        self._rep_start:    Optional[float]   = None
        self.current_report: Optional[FatigueReport] = None

    # ── Rep lifecycle ──────────────────────────────────────────────────────────

    def begin_rep(self, angle: float):
        """Call when a rep starts (position transitions to 'down')."""
        self._rep_angles = [angle]
        self._rep_start  = time.time()

    def update(self, angle: float):
        """Call every frame during a rep to accumulate angle samples."""
        if self._rep_start is not None and angle is not None:
            self._rep_angles.append(angle)

    def end_rep(self, rep_number: int) -> FatigueReport:
        """
        Call when a rep completes (position returns to 'up').
        Computes snapshot, updates baseline if needed, returns FatigueReport.
        """
        if self._rep_start is None or len(self._rep_angles) < 3:
            return self._no_data_report()

        duration  = time.time() - self._rep_start
        rom       = float(np.max(self._rep_angles) - np.min(self._rep_angles))
        stability = float(np.std(self._rep_angles))

        snap = RepSnapshot(
            rep_number=rep_number,
            duration=duration,
            rom=max(rom, 1.0),
            stability=max(stability, 0.1),
        )
        self._snapshots.append(snap)

        # Build baseline from first BASELINE_REPS reps
        if len(self._snapshots) == BASELINE_REPS:
            self._build_baseline()

        # Analyse if we have enough data
        if self._baseline and len(self._snapshots) > BASELINE_REPS:
            report = self._analyse(snap)
        else:
            report = FatigueReport(
                state="fresh",
                speed_drop=None,
                rom_drop=None,
                stability_ratio=None,
                signals_fired=[],
                message=f"Building baseline ({len(self._snapshots)}/{BASELINE_REPS} reps)…",
            )

        self.current_report = report
        self._rep_angles = []
        self._rep_start  = None
        return report

    # ── Analysis ──────────────────────────────────────────────────────────────

    def _build_baseline(self):
        base_snaps = self._snapshots[:BASELINE_REPS]
        self._baseline = {
            "duration":  np.mean([s.duration  for s in base_snaps]),
            "rom":       np.mean([s.rom        for s in base_snaps]),
            "stability": np.mean([s.stability  for s in base_snaps]),
        }

    def _analyse(self, snap: RepSnapshot) -> FatigueReport:
        b = self._baseline
        signals_fired = []

        # ── Signal 1: speed drop (rep taking longer) ──
        speed_drop = (snap.duration - b["duration"]) / max(b["duration"], 0.1)
        if speed_drop >= SPEED_DROP_WARN:
            signals_fired.append("speed")

        # ── Signal 2: ROM drop ──
        rom_drop = (b["rom"] - snap.rom) / max(b["rom"], 1.0)
        if rom_drop >= ROM_DROP_WARN:
            signals_fired.append("rom")

        # ── Signal 3: stability degradation ──
        stab_ratio = snap.stability / max(b["stability"], 0.1)
        if stab_ratio >= STABILITY_WARN:
            signals_fired.append("stability")

        # ── Determine state ──
        critical = (
            speed_drop >= SPEED_DROP_UNSAFE
            or rom_drop >= ROM_DROP_UNSAFE
            or stab_ratio >= STABILITY_UNSAFE
        )

        if len(signals_fired) >= 3 or (len(signals_fired) >= 2 and critical):
            state = "unsafe"
        elif len(signals_fired) >= 2:
            state = "fatiguing"
        else:
            state = "fresh"

        message = _fatigue_message(state, signals_fired)

        return FatigueReport(
            state=state,
            speed_drop=round(speed_drop, 3),
            rom_drop=round(rom_drop, 3),
            stability_ratio=round(stab_ratio, 3),
            signals_fired=signals_fired,
            message=message,
        )

    # ── Utilities ──────────────────────────────────────────────────────────────

    def _no_data_report(self) -> FatigueReport:
        return FatigueReport(
            state="fresh",
            speed_drop=None, rom_drop=None, stability_ratio=None,
            signals_fired=[], message="Waiting for rep data…",
        )

    def reset(self):
        """Call between sets or exercises."""
        self._snapshots    = []
        self._baseline     = None
        self._rep_angles   = []
        self._rep_start    = None
        self.current_report = None

    @property
    def rep_count(self) -> int:
        return len(self._snapshots)

    @property
    def signal_summary(self) -> dict:
        """Return latest signal values for dashboard display."""
        if not self.current_report:
            return {}
        r = self.current_report
        return {
            "state":           r.state,
            "speed_drop_pct":  round((r.speed_drop  or 0) * 100, 1),
            "rom_drop_pct":    round((r.rom_drop     or 0) * 100, 1),
            "stability_ratio": round(r.stability_ratio or 1.0, 2),
            "signals":         r.signals_fired,
        }

    def history_df(self):
        """Return snapshot history as a list of dicts for dashboard charts."""
        return [
            {
                "rep":       s.rep_number,
                "duration":  round(s.duration,  2),
                "rom":       round(s.rom,        1),
                "stability": round(s.stability,  2),
            }
            for s in self._snapshots
        ]


# ─── Message builder ───────────────────────────────────────────────────────────

def _fatigue_message(state: str, signals: list[str]) -> str:
    if state == "fresh":
        return "Looking strong — keep it up"

    parts = []
    if "speed"     in signals: parts.append("reps slowing down")
    if "rom"       in signals: parts.append("range of motion dropping")
    if "stability" in signals: parts.append("form getting shaky")

    detail = ", ".join(parts) if parts else "multiple signals"

    if state == "fatiguing":
        return f"Fatigue detected — {detail}"
    else:
        return f"Stop or rest now — {detail}"
