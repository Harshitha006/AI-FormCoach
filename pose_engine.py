"""
Module 1 — Pose Engine
-----------------------
Responsibilities:
  - Open webcam via OpenCV
  - Extract 33 body landmarks using MediaPipe Pose
  - Calculate joint angles (hip, knee, elbow, shoulder)
  - Draw live skeleton + angle overlay on video frame
  - Export: PoseEngine class for use by rep_counter, form_rules, fatigue_detector

Usage:
  python pose_engine.py          # runs live demo with angle overlay
"""

import cv2
import mediapipe as mp
import numpy as np
from dataclasses import dataclass
from typing import Optional
import os


# ─── Data structures ───────────────────────────────────────────────────────────

@dataclass
class Keypoints:
    """Holds the raw (x, y, z, visibility) for all 33 MediaPipe landmarks,
    plus pre-computed (x, y) pixel coords for the joints we care about."""

    landmarks: list           # list of objects with x, y, z, visibility attributes
    frame_h: int
    frame_w: int

    def pixel(self, idx: int) -> tuple[int, int]:
        """Return (px, py) pixel coords for a landmark index."""
        lm = self.landmarks[idx]
        return int(lm.x * self.frame_w), int(lm.y * self.frame_h)

    def visible(self, idx: int, threshold: float = 0.5) -> bool:
        """Return True if the landmark is visible enough to trust."""
        return self.landmarks[idx].visibility >= threshold


@dataclass
class JointAngles:
    """Computed angles for all major joints, in degrees. None = not visible."""
    left_elbow:   Optional[float]
    right_elbow:  Optional[float]
    left_shoulder: Optional[float]
    right_shoulder: Optional[float]
    left_hip:     Optional[float]
    right_hip:    Optional[float]
    left_knee:    Optional[float]
    right_knee:   Optional[float]
    left_ankle:   Optional[float]
    right_ankle:  Optional[float]
    back_angle:   Optional[float]   # trunk lean (shoulder–hip–knee)


# ─── Landmark index map ────────────────────────────────────────────────────────
# MediaPipe Pose landmark indices (33 total)
LM = {
    "nose":           0,
    "left_shoulder":  11,
    "right_shoulder": 12,
    "left_elbow":     13,
    "right_elbow":    14,
    "left_wrist":     15,
    "right_wrist":    16,
    "left_hip":       23,
    "right_hip":      24,
    "left_knee":      25,
    "right_knee":     26,
    "left_ankle":     27,
    "right_ankle":    28,
    "left_heel":      29,
    "right_heel":     30,
}


# ─── Core math ─────────────────────────────────────────────────────────────────

def get_angle(a: tuple, b: tuple, c: tuple) -> float:
    """
    Calculate the angle at point B formed by the vectors B→A and B→C.
    a, b, c are (x, y) coordinate tuples (pixel or normalised).
    Returns angle in degrees [0, 180].
    """
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    c = np.array(c, dtype=float)

    ba = a - b
    bc = c - b

    cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_angle)))


# ─── PoseEngine class ──────────────────────────────────────────────────────────

class PoseEngine:
    """
    Wraps MediaPipe Pose Tasks API. Call process_frame() on each BGR frame to get
    Keypoints and JointAngles back, plus the annotated frame.
    """

    # Connections to draw (pairs of landmark indices)
    SKELETON_CONNECTIONS = [
        (LM["left_shoulder"],  LM["right_shoulder"]),
        (LM["left_shoulder"],  LM["left_elbow"]),
        (LM["left_elbow"],     LM["left_wrist"]),
        (LM["right_shoulder"], LM["right_elbow"]),
        (LM["right_elbow"],    LM["right_wrist"]),
        (LM["left_shoulder"],  LM["left_hip"]),
        (LM["right_shoulder"], LM["right_hip"]),
        (LM["left_hip"],       LM["right_hip"]),
        (LM["left_hip"],       LM["left_knee"]),
        (LM["left_knee"],      LM["left_ankle"]),
        (LM["right_hip"],      LM["right_knee"]),
        (LM["right_knee"],     LM["right_ankle"]),
    ]

    def __init__(
        self,
        model_complexity: int = 1,
        min_detection_confidence: float = 0.6,
        min_tracking_confidence: float = 0.5,
    ):
        # MediaPipe Tasks API Setup
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        model_path = os.path.join(os.path.dirname(__file__), "pose_landmarker.task")
        if not os.path.exists(model_path):
             # Fallback to current working directory if file not next to script
             model_path = "pose_landmarker.task"

        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=min_detection_confidence,
            min_pose_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_segmentation_masks=False,
        )
        self.detector = vision.PoseLandmarker.create_from_options(options)

    def process_frame(
        self, frame: np.ndarray, draw_overlay: bool = True
    ) -> tuple[Optional["Keypoints"], Optional["JointAngles"], np.ndarray]:
        """
        Run pose estimation on a single BGR frame using Tasks API.
        """
        out_frame = frame.copy()
        h, w = frame.shape[:2]

        # Convert to RGB and then to mp.Image
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # Process the image
        results = self.detector.detect(mp_image)

        if not results.pose_landmarks:
            _draw_no_pose_warning(out_frame)
            return None, None, out_frame

        # The Tasks API returns a list of poses, each pose is a list of landmarks
        # We assume one pose as num_poses=1
        lms = results.pose_landmarks[0]
        kp = Keypoints(landmarks=lms, frame_h=h, frame_w=w)
        angles = self._compute_angles(kp)

        if draw_overlay:
            self._draw_skeleton(out_frame, kp)
            self._draw_angles(out_frame, kp, angles)

        return kp, angles, out_frame

    def _compute_angles(self, kp: "Keypoints") -> "JointAngles":
        """Compute all joint angles from keypoints."""

        def angle_if_visible(a_idx, b_idx, c_idx) -> Optional[float]:
            if kp.visible(a_idx) and kp.visible(b_idx) and kp.visible(c_idx):
                return get_angle(kp.pixel(a_idx), kp.pixel(b_idx), kp.pixel(c_idx))
            return None

        return JointAngles(
            left_elbow=angle_if_visible(
                LM["left_shoulder"], LM["left_elbow"], LM["left_wrist"]
            ),
            right_elbow=angle_if_visible(
                LM["right_shoulder"], LM["right_elbow"], LM["right_wrist"]
            ),
            left_shoulder=angle_if_visible(
                LM["left_elbow"], LM["left_shoulder"], LM["left_hip"]
            ),
            right_shoulder=angle_if_visible(
                LM["right_elbow"], LM["right_shoulder"], LM["right_hip"]
            ),
            left_hip=angle_if_visible(
                LM["left_shoulder"], LM["left_hip"], LM["left_knee"]
            ),
            right_hip=angle_if_visible(
                LM["right_shoulder"], LM["right_hip"], LM["right_knee"]
            ),
            left_knee=angle_if_visible(
                LM["left_hip"], LM["left_knee"], LM["left_ankle"]
            ),
            right_knee=angle_if_visible(
                LM["right_hip"], LM["right_knee"], LM["right_ankle"]
            ),
            left_ankle=angle_if_visible(
                LM["left_knee"], LM["left_ankle"], LM["left_heel"]
            ),
            right_ankle=angle_if_visible(
                LM["right_knee"], LM["right_ankle"], LM["right_heel"]
            ),
            back_angle=angle_if_visible(
                LM["left_shoulder"], LM["left_hip"], LM["left_knee"]
            ),
        )

    def _draw_skeleton(self, frame: np.ndarray, kp: "Keypoints") -> None:
        """Draw skeleton lines between landmark pairs."""
        for a_idx, b_idx in self.SKELETON_CONNECTIONS:
            if kp.visible(a_idx) and kp.visible(b_idx):
                cv2.line(frame, kp.pixel(a_idx), kp.pixel(b_idx), (0, 255, 180), 2)

        # Draw landmark dots
        for idx in LM.values():
            if kp.visible(idx):
                cv2.circle(frame, kp.pixel(idx), 5, (255, 255, 255), -1)
                cv2.circle(frame, kp.pixel(idx), 5, (0, 200, 150), 2)

    def _draw_angles(self, frame: np.ndarray, kp: "Keypoints", angles: "JointAngles") -> None:
        """Draw angle values near the relevant joints."""
        pairs = [
            (LM["left_elbow"],   angles.left_elbow,   "L elbow"),
            (LM["right_elbow"],  angles.right_elbow,  "R elbow"),
            (LM["left_knee"],    angles.left_knee,    "L knee"),
            (LM["right_knee"],   angles.right_knee,   "R knee"),
            (LM["left_hip"],     angles.left_hip,     "L hip"),
            (LM["right_hip"],    angles.right_hip,    "R hip"),
            (LM["left_shoulder"], angles.left_shoulder, "L shldr"),
            (LM["right_shoulder"], angles.right_shoulder, "R shldr"),
        ]
        for lm_idx, angle_val, label in pairs:
            if angle_val is not None and kp.visible(lm_idx):
                px, py = kp.pixel(lm_idx)
                text = f"{int(angle_val)}"
                # Small background pill for readability
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
                cv2.rectangle(frame, (px + 8, py - th - 4), (px + 10 + tw, py + 2),
                              (0, 0, 0), -1)
                cv2.putText(frame, text, (px + 9, py - 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 200), 1, cv2.LINE_AA)

    def release(self):
        self.detector.close()


# ─── Helpers ───────────────────────────────────────────────────────────────────

def _draw_no_pose_warning(frame: np.ndarray) -> None:
    h, w = frame.shape[:2]
    cv2.putText(
        frame, "No pose detected",
        (w // 2 - 120, h // 2),
        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 80, 255), 2, cv2.LINE_AA,
    )


def draw_status_bar(
    frame: np.ndarray,
    lines: list[str],
    color: tuple = (255, 255, 255),
) -> None:
    """
    Draw a semi-transparent top status bar with multiple text lines.
    Used by rep_counter.py and coach.py to show reps, sets, state.
    """
    bar_h = 28 * len(lines) + 12
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (frame.shape[1], bar_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    for i, line in enumerate(lines):
        cv2.putText(
            frame, line,
            (14, 28 + i * 28),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 1, cv2.LINE_AA,
        )


# ─── Standalone demo ───────────────────────────────────────────────────────────

def run_demo():
    """
    Live webcam demo. Press Q to quit.
    Shows skeleton overlay + all joint angles on screen.
    """
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Check camera index.")

    engine = PoseEngine(model_complexity=1)
    print("Pose engine running — press Q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)   # mirror for natural feel
        kp, angles, out_frame = engine.process_frame(frame)

        # Status bar
        if angles:
            lines = [
                f"L knee: {int(angles.left_knee):.0f}°   R knee: {int(angles.right_knee):.0f}°"
                if angles.left_knee and angles.right_knee else "Knees: not visible",
                f"L elbow: {int(angles.left_elbow):.0f}°  R elbow: {int(angles.right_elbow):.0f}°"
                if angles.left_elbow and angles.right_elbow else "Elbows: not visible",
                f"Back angle: {int(angles.back_angle):.0f}°"
                if angles.back_angle else "Back: not visible",
            ]
        else:
            lines = ["No pose detected"]

        draw_status_bar(out_frame, lines)

        cv2.imshow("Pose Engine — Module 1", out_frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    engine.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_demo()
