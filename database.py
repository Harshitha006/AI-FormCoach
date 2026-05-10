"""
Module 4b — Database
----------------------
Responsibilities:
  - Persist workout sessions, sets, form events, fatigue events
  - Store and load mistake memory across sessions
  - Query history for dashboard charts
  - Export: WorkoutDB class

Schema:
  sessions       — one row per workout session
  sets           — one row per set within a session
  form_events    — one row per form violation per rep
  fatigue_events — one row per rep's fatigue state
  mistake_memory — aggregated mistake rates per exercise+rule (persists across sessions)
  coach_actions  — log of every coach intervention
"""

import sqlite3
import time
import json
from pathlib import Path


DB_PATH = Path("data/workout_history.db")


class WorkoutDB:
    """
    SQLite wrapper for the fitness tracker.

    Usage:
        db = WorkoutDB()
        session_id = db.start_session(["squat"])
        set_id = db.start_set(session_id, set_number=1, exercise="squat")
        db.log_form_event(set_id, rep=1, rule_id="squat_depth", severity="warn")
        db.log_fatigue_event(set_id, rep=1, state="fatiguing", speed_drop=0.3)
        db.end_set(set_id, reps_completed=8, form_score=0.82)
        db.end_session(session_id)
        db.save_mistake_memory(coach.mistake_summary())
    """

    def __init__(self, path: Path = DB_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._create_tables()

    # ── Schema ────────────────────────────────────────────────────────────────

    def _create_tables(self):
        self.conn.executescript("""
        CREATE TABLE IF NOT EXISTS sessions (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            started_at  REAL    NOT NULL,
            ended_at    REAL,
            exercises   TEXT,
            notes       TEXT
        );

        CREATE TABLE IF NOT EXISTS sets (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id      INTEGER NOT NULL REFERENCES sessions(id),
            set_number      INTEGER NOT NULL,
            exercise        TEXT    NOT NULL,
            started_at      REAL    NOT NULL,
            ended_at        REAL,
            reps_completed  INTEGER DEFAULT 0,
            reps_target     INTEGER DEFAULT 10,
            form_score      REAL,
            avg_duration    REAL,
            avg_rom         REAL,
            fatigue_state   TEXT
        );

        CREATE TABLE IF NOT EXISTS form_events (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            set_id      INTEGER NOT NULL REFERENCES sets(id),
            rep_number  INTEGER NOT NULL,
            rule_id     TEXT    NOT NULL,
            severity    TEXT    NOT NULL,
            angle_val   REAL,
            joint       TEXT,
            timestamp   REAL    NOT NULL
        );

        CREATE TABLE IF NOT EXISTS fatigue_events (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            set_id          INTEGER NOT NULL REFERENCES sets(id),
            rep_number      INTEGER NOT NULL,
            state           TEXT    NOT NULL,
            speed_drop      REAL,
            rom_drop        REAL,
            stability_ratio REAL,
            signals         TEXT,
            timestamp       REAL NOT NULL
        );

        CREATE TABLE IF NOT EXISTS mistake_memory (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            exercise    TEXT NOT NULL,
            rule_id     TEXT NOT NULL,
            message     TEXT,
            count       INTEGER DEFAULT 0,
            total_reps  INTEGER DEFAULT 0,
            rate_pct    REAL    DEFAULT 0,
            recurring   INTEGER DEFAULT 0,
            updated_at  REAL,
            UNIQUE(exercise, rule_id)
        );

        CREATE TABLE IF NOT EXISTS coach_actions (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id  INTEGER REFERENCES sessions(id),
            exercise    TEXT,
            rep         INTEGER,
            action      TEXT,
            message     TEXT,
            timestamp   REAL NOT NULL
        );
        """)
        self.conn.commit()

    # ── Session lifecycle ─────────────────────────────────────────────────────

    def start_session(self, exercises: list = None) -> int:
        cur = self.conn.execute(
            "INSERT INTO sessions (started_at, exercises) VALUES (?, ?)",
            (time.time(), json.dumps(exercises or [])),
        )
        self.conn.commit()
        return cur.lastrowid

    def end_session(self, session_id: int):
        self.conn.execute(
            "UPDATE sessions SET ended_at=? WHERE id=?",
            (time.time(), session_id),
        )
        self.conn.commit()

    # ── Set lifecycle ─────────────────────────────────────────────────────────

    def start_set(self, session_id: int, set_number: int, exercise: str) -> int:
        cur = self.conn.execute(
            "INSERT INTO sets (session_id, set_number, exercise, started_at) VALUES (?,?,?,?)",
            (session_id, set_number, exercise, time.time()),
        )
        self.conn.commit()
        return cur.lastrowid

    def end_set(
        self,
        set_id: int,
        reps_completed: int,
        reps_target: int = 10,
        form_score: float = 1.0,
        avg_duration: float = None,
        avg_rom: float = None,
        fatigue_state: str = "fresh",
    ):
        self.conn.execute(
            """UPDATE sets SET ended_at=?, reps_completed=?, reps_target=?,
               form_score=?, avg_duration=?, avg_rom=?, fatigue_state=?
               WHERE id=?""",
            (time.time(), reps_completed, reps_target,
             form_score, avg_duration, avg_rom, fatigue_state, set_id),
        )
        self.conn.commit()

    # ── Event logging ─────────────────────────────────────────────────────────

    def log_form_event(
        self,
        set_id: int,
        rep_number: int,
        rule_id: str,
        severity: str,
        angle_val: float = None,
        joint: str = None,
    ):
        self.conn.execute(
            """INSERT INTO form_events
               (set_id, rep_number, rule_id, severity, angle_val, joint, timestamp)
               VALUES (?,?,?,?,?,?,?)""",
            (set_id, rep_number, rule_id, severity, angle_val, joint, time.time()),
        )
        self.conn.commit()

    def log_fatigue_event(
        self,
        set_id: int,
        rep_number: int,
        state: str,
        speed_drop: float = None,
        rom_drop: float = None,
        stability_ratio: float = None,
        signals: list = None,
    ):
        self.conn.execute(
            """INSERT INTO fatigue_events
               (set_id, rep_number, state, speed_drop, rom_drop,
                stability_ratio, signals, timestamp)
               VALUES (?,?,?,?,?,?,?,?)""",
            (set_id, rep_number, state, speed_drop, rom_drop,
             stability_ratio, json.dumps(signals or []), time.time()),
        )
        self.conn.commit()

    def log_coach_action(
        self,
        session_id: int,
        exercise: str,
        rep: int,
        action: str,
        message: str,
    ):
        self.conn.execute(
            """INSERT INTO coach_actions
               (session_id, exercise, rep, action, message, timestamp)
               VALUES (?,?,?,?,?,?)""",
            (session_id, exercise, rep, action, message, time.time()),
        )
        self.conn.commit()

    # ── Mistake memory ────────────────────────────────────────────────────────

    def save_mistake_memory(self, summary: list):
        """Upsert mistake memory from coach.mistake_summary()."""
        for row in summary:
            self.conn.execute(
                """INSERT INTO mistake_memory
                   (exercise, rule_id, message, count, total_reps,
                    rate_pct, recurring, updated_at)
                   VALUES (?,?,?,?,?,?,?,?)
                   ON CONFLICT(exercise, rule_id) DO UPDATE SET
                     count=excluded.count,
                     total_reps=excluded.total_reps,
                     rate_pct=excluded.rate_pct,
                     recurring=excluded.recurring,
                     updated_at=excluded.updated_at""",
                (
                    row["exercise"], row["rule_id"], row["message"],
                    row["count"], row["total_reps"], row["rate_pct"],
                    int(row["recurring"]), time.time(),
                ),
            )
        self.conn.commit()

    def load_mistake_memory(self) -> list:
        rows = self.conn.execute(
            "SELECT * FROM mistake_memory ORDER BY rate_pct DESC"
        ).fetchall()
        return [dict(r) for r in rows]

    # ── Dashboard queries ─────────────────────────────────────────────────────

    def recent_sessions(self, limit: int = 10) -> list:
        rows = self.conn.execute(
            """SELECT s.id, s.started_at, s.ended_at, s.exercises,
                      COUNT(st.id)           AS total_sets,
                      SUM(st.reps_completed) AS total_reps,
                      AVG(st.form_score)     AS avg_form_score
               FROM sessions s
               LEFT JOIN sets st ON st.session_id = s.id
               GROUP BY s.id
               ORDER BY s.started_at DESC LIMIT ?""",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    def session_sets(self, session_id: int) -> list:
        rows = self.conn.execute(
            "SELECT * FROM sets WHERE session_id=? ORDER BY set_number",
            (session_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def fatigue_history(self, session_id: int) -> list:
        rows = self.conn.execute(
            """SELECT fe.rep_number, fe.state, fe.speed_drop, fe.rom_drop,
                      fe.stability_ratio, fe.signals, st.exercise, st.set_number
               FROM fatigue_events fe
               JOIN sets st ON st.id = fe.set_id
               WHERE st.session_id=?
               ORDER BY st.set_number, fe.rep_number""",
            (session_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def form_error_summary(self, session_id: int) -> list:
        rows = self.conn.execute(
            """SELECT fe.rule_id, fe.severity, COUNT(*) as count, st.exercise
               FROM form_events fe
               JOIN sets st ON st.id = fe.set_id
               WHERE st.session_id=?
               GROUP BY fe.rule_id, st.exercise
               ORDER BY count DESC""",
            (session_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def form_score_trend(self, exercise: str, limit: int = 20) -> list:
        rows = self.conn.execute(
            """SELECT st.set_number, st.form_score, st.reps_completed,
                      st.fatigue_state, s.started_at
               FROM sets st
               JOIN sessions s ON s.id = st.session_id
               WHERE st.exercise=?
               ORDER BY s.started_at DESC, st.set_number DESC LIMIT ?""",
            (exercise, limit),
        ).fetchall()
        return [dict(r) for r in reversed(rows)]

    def top_mistakes(self, limit: int = 5) -> list:
        rows = self.conn.execute(
            """SELECT * FROM mistake_memory
               WHERE recurring=1
               ORDER BY rate_pct DESC LIMIT ?""",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    def close(self):
        self.conn.close()
