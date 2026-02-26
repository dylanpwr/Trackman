"""
analyzer.py — IronSight Computer Vision Core
=============================================
Handles all MediaPipe BlazePose landmark extraction, pixel-to-meter calibration,
joint angle computation, and annotated frame rendering.

Coordinate convention
---------------------
MediaPipe returns normalized (x, y) with y increasing **downward** (image space).
This module inverts y immediately in `_extract_landmarks_px` so that all downstream
data uses the physics convention: **y increases upward**.

Velocity sign convention: positive vy_ms = bar moving up (concentric), negative = down (eccentric).
"""

from __future__ import annotations

import base64
import io
import logging
import math
import os
import tempfile
from dataclasses import dataclass, field
from typing import Callable, Optional

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PLATE_DIAMETER_M: float = 0.45  # Standard 45 lb plate outer diameter in metres

VISIBILITY_THRESHOLD: float = 0.5

OVERLAY_TRAIL_LENGTH: int = 30  # Number of historical bar positions to draw

# m/s range for velocity→colour mapping (used in bar path trail)
VELOCITY_COLORMAP_MIN: float = 0.0
VELOCITY_COLORMAP_MAX: float = 1.5

# MediaPipe landmark names used for bar tracking and joint angles
BAR_TRACKING_PRIMARY: tuple[str, str] = ("LEFT_WRIST", "RIGHT_WRIST")
BAR_TRACKING_FALLBACK: tuple[str, str] = ("LEFT_ELBOW", "RIGHT_ELBOW")

JOINT_ANGLE_LANDMARKS: dict[str, tuple[str, str, str]] = {
    "knee_left":   ("LEFT_HIP",        "LEFT_KNEE",   "LEFT_ANKLE"),
    "knee_right":  ("RIGHT_HIP",       "RIGHT_KNEE",  "RIGHT_ANKLE"),
    "hip_left":    ("LEFT_SHOULDER",   "LEFT_HIP",    "LEFT_KNEE"),
    "hip_right":   ("RIGHT_SHOULDER",  "RIGHT_HIP",   "RIGHT_KNEE"),
    "ankle_left":  ("LEFT_KNEE",       "LEFT_ANKLE",  "LEFT_HEEL"),
    "ankle_right": ("RIGHT_KNEE",      "RIGHT_ANKLE", "RIGHT_HEEL"),
}

BAR_REFERENCE_LANDMARKS: dict[str, tuple[str, str]] = {
    "squat":    ("LEFT_ANKLE",    "RIGHT_ANKLE"),
    "deadlift": ("LEFT_ANKLE",    "RIGHT_ANKLE"),
    "bench":    ("LEFT_SHOULDER", "RIGHT_SHOULDER"),
}

SYMMETRY_PAIRS: list[tuple[str, str]] = [
    ("LEFT_HIP",   "RIGHT_HIP"),
    ("LEFT_KNEE",  "RIGHT_KNEE"),
    ("LEFT_WRIST", "RIGHT_WRIST"),
]

# Minimum landmark visibility warning threshold (proportion of bad frames)
LOW_VISIBILITY_WARNING_THRESHOLD: float = 0.30


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class ProcessedVideoResult:
    """Output of LiftAnalyzer.process_video(). Passed to stats_engine and app.py."""

    kinematics: pd.DataFrame
    """Raw KinematicsDF — columns defined in LiftAnalyzer._build_kinematics_df."""

    overlay_frames: list[np.ndarray]
    """BGR annotated frames ready for video encoding."""

    fps: float
    frame_count: int
    frame_width: int
    frame_height: int
    calibration_m_per_px: float
    lift_type: str
    warnings: list[str]


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class LandmarkExtractionError(Exception):
    """Raised when critical landmarks are absent or below the visibility threshold."""


class CalibrationError(ValueError):
    """Raised when the plate diameter pixel value is invalid."""


class VideoEncodingError(RuntimeError):
    """Raised when cv2.VideoWriter produces a zero-byte or corrupt output file."""


# ---------------------------------------------------------------------------
# Main analyser class
# ---------------------------------------------------------------------------

class LiftAnalyzer:
    """
    Processes a single lift video through MediaPipe BlazePose and produces
    calibrated kinematic data alongside colour-annotated overlay frames.

    Parameters
    ----------
    lift_type : str
        One of ``"squat"``, ``"bench"``, ``"deadlift"``.
    plate_diameter_px : float
        Pixel diameter of a visible 45 lb plate used for calibration.
        Converted internally to ``m_per_px = PLATE_DIAMETER_M / plate_diameter_px``.
    visibility_threshold : float
        Minimum MediaPipe visibility score to trust a landmark (default 0.5).
    pose_model_complexity : int
        0 = Lite, 1 = Full (recommended), 2 = Heavy. Affects accuracy and speed.
    """

    def __init__(
        self,
        lift_type: str,
        plate_diameter_px: float,
        visibility_threshold: float = VISIBILITY_THRESHOLD,
        pose_model_complexity: int = 1,
    ) -> None:
        if lift_type not in BAR_REFERENCE_LANDMARKS:
            raise ValueError(f"lift_type must be one of {list(BAR_REFERENCE_LANDMARKS)}; got {lift_type!r}")
        self.lift_type = lift_type
        self.m_per_px = self.calibrate(plate_diameter_px)
        self.visibility_threshold = visibility_threshold
        self.pose_model_complexity = pose_model_complexity

        self._mp_pose = mp.solutions.pose
        self._mp_draw = mp.solutions.drawing_utils
        self._mp_styles = mp.solutions.drawing_styles

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def calibrate(self, plate_diameter_px: float) -> float:
        """
        Update and return the metres-per-pixel scalar.

        ``m_per_px = PLATE_DIAMETER_M / plate_diameter_px``

        Sanity check: a typical plate at arm's length should produce
        0.001–0.01 m/px.  Values outside this range trigger a warning.
        """
        if plate_diameter_px <= 0:
            raise CalibrationError(f"plate_diameter_px must be > 0; got {plate_diameter_px}")
        m_per_px = PLATE_DIAMETER_M / plate_diameter_px
        if not (0.001 <= m_per_px <= 0.01):
            logger.warning(
                "Calibration scalar %.5f m/px is outside the expected range (0.001–0.01). "
                "Verify that plate_diameter_px was measured correctly.",
                m_per_px,
            )
        self.m_per_px = m_per_px
        return m_per_px

    def process_video(
        self,
        video_path: str,
        progress_callback: Optional[Callable[[float], None]] = None,
    ) -> ProcessedVideoResult:
        """
        Main entry point.  Opens *video_path* with ``cv2.VideoCapture``,
        runs BlazePose frame-by-frame, builds KinematicsDF, and renders
        colour-coded bar path overlays.

        Parameters
        ----------
        video_path : str
            Absolute path to the uploaded video file.
        progress_callback : callable, optional
            Called with a float in [0.0, 1.0] after each frame.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")

        fps: float = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames: int = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_w: int = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h: int = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        pose_frames: list[dict] = []
        overlay_frames: list[np.ndarray] = []
        low_vis_count: int = 0
        warnings: list[str] = []

        with self._mp_pose.Pose(
            model_complexity=self.pose_model_complexity,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as pose:
            frame_idx = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                pose_frame, vis_ok = self._process_frame(frame, frame_idx, fps, frame_w, frame_h, pose)

                if not vis_ok:
                    low_vis_count += 1

                if pose_frame is not None:
                    pose_frames.append(pose_frame)

                annotated = self._draw_overlay(frame.copy(), pose_frame, pose_frames, frame_w, frame_h)
                overlay_frames.append(annotated)

                if progress_callback and total_frames > 0:
                    progress_callback(frame_idx / total_frames)

                frame_idx += 1

        cap.release()

        if total_frames > 0 and low_vis_count / max(total_frames, 1) > LOW_VISIBILITY_WARNING_THRESHOLD:
            warnings.append(
                f"{low_vis_count} / {total_frames} frames ({100*low_vis_count//total_frames}%) "
                "had low landmark visibility. Consider using a higher-angle camera "
                "or better lighting."
            )

        kinematics_df = self._build_kinematics_df(pose_frames, fps)

        if progress_callback:
            progress_callback(1.0)

        return ProcessedVideoResult(
            kinematics=kinematics_df,
            overlay_frames=overlay_frames,
            fps=fps,
            frame_count=len(overlay_frames),
            frame_width=frame_w,
            frame_height=frame_h,
            calibration_m_per_px=self.m_per_px,
            lift_type=self.lift_type,
            warnings=warnings,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _process_frame(
        self,
        frame: np.ndarray,
        frame_idx: int,
        fps: float,
        frame_w: int,
        frame_h: int,
        pose,
    ) -> tuple[Optional[dict], bool]:
        """
        Run BlazePose on a single frame and extract kinematic data.

        Returns
        -------
        pose_frame : dict or None
            Per-frame data dict, or None if no landmarks detected.
        visibility_ok : bool
            True if all critical landmarks exceeded the visibility threshold.
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = pose.process(rgb)

        if not results.pose_landmarks:
            return None, False

        try:
            landmarks = self._extract_landmarks_px(results.pose_landmarks, frame_w, frame_h)
        except LandmarkExtractionError:
            return None, False

        # Determine bar position — prefer wrists, fall back to elbows
        bar_x_px, bar_y_px, used_fallback = self._get_bar_position_px(landmarks, frame_w, frame_h)

        bar_x_m = bar_x_px * self.m_per_px
        bar_y_m = bar_y_px * self.m_per_px  # y already inverted → increases upward

        # Reference point for horizontal deviation
        ref_l, ref_r = BAR_REFERENCE_LANDMARKS[self.lift_type]
        ref_x_px = (landmarks[ref_l][0] + landmarks[ref_r][0]) / 2.0
        ref_x_m = ref_x_px * self.m_per_px

        # Joint angles (scale-invariant: no calibration needed)
        angles: dict[str, float] = {}
        for angle_name, (lm_a, lm_b, lm_c) in JOINT_ANGLE_LANDMARKS.items():
            if lm_a in landmarks and lm_b in landmarks and lm_c in landmarks:
                angles[angle_name] = self._calculate_angle(
                    landmarks[lm_a], landmarks[lm_b], landmarks[lm_c]
                )
            else:
                angles[angle_name] = float("nan")

        # Per-frame symmetry (raw pixel y, used later for scoring)
        sym_data: dict[str, float] = {}
        for lm_l, lm_r in SYMMETRY_PAIRS:
            if lm_l in landmarks and lm_r in landmarks:
                sym_data[f"sym_{lm_l.lower()}_{lm_r.lower()}_dy_px"] = abs(
                    landmarks[lm_l][1] - landmarks[lm_r][1]
                )

        # Check visibility of all critical landmarks
        vis_names = list(BAR_TRACKING_PRIMARY) + [
            lm for triplet in JOINT_ANGLE_LANDMARKS.values() for lm in triplet
        ]
        visibility_ok = all(
            results.pose_landmarks.landmark[
                self._mp_pose.PoseLandmark[name].value
            ].visibility >= self.visibility_threshold
            for name in vis_names
            if hasattr(self._mp_pose.PoseLandmark, name)
        )

        pose_frame = {
            "frame_idx": frame_idx,
            "timestamp_s": frame_idx / fps,
            "bar_x_px": bar_x_px,
            "bar_y_px": bar_y_px,
            "bar_x_m": bar_x_m,
            "bar_y_m": bar_y_m,
            "ref_x_m": ref_x_m,
            "used_fallback_landmarks": used_fallback,
            "visibility_ok": visibility_ok,
            **angles,
            **sym_data,
            # Store raw landmarks for overlay rendering
            "_landmarks": landmarks,
            "_pose_results": results,
        }
        return pose_frame, visibility_ok

    def _extract_landmarks_px(
        self,
        pose_landmarks,
        frame_w: int,
        frame_h: int,
    ) -> dict[str, tuple[float, float]]:
        """
        Convert normalised MediaPipe landmark coordinates to pixel space.

        **y-axis inversion is applied here** so all downstream code uses
        the physics convention (y increases upward).

        Returns dict keyed by PoseLandmark name string, values are (x_px, y_px).
        """
        lm_map: dict[str, tuple[float, float]] = {}
        for lm_enum in self._mp_pose.PoseLandmark:
            lm = pose_landmarks.landmark[lm_enum.value]
            x_px = lm.x * frame_w
            # Invert y: MediaPipe y=0 is top → physics y=0 is bottom
            y_px = (1.0 - lm.y) * frame_h
            lm_map[lm_enum.name] = (x_px, y_px)
        return lm_map

    def _get_bar_position_px(
        self,
        landmarks: dict[str, tuple[float, float]],
        frame_w: int,
        frame_h: int,
    ) -> tuple[float, float, bool]:
        """
        Return (bar_x_px, bar_y_px, used_fallback).
        Prefers wrist landmarks; falls back to elbows if wrists are absent.
        """
        lm_l, lm_r = BAR_TRACKING_PRIMARY
        if lm_l in landmarks and lm_r in landmarks:
            x = (landmarks[lm_l][0] + landmarks[lm_r][0]) / 2.0
            y = (landmarks[lm_l][1] + landmarks[lm_r][1]) / 2.0
            return x, y, False

        fb_l, fb_r = BAR_TRACKING_FALLBACK
        if fb_l in landmarks and fb_r in landmarks:
            x = (landmarks[fb_l][0] + landmarks[fb_r][0]) / 2.0
            y = (landmarks[fb_l][1] + landmarks[fb_r][1]) / 2.0
            return x, y, True

        raise LandmarkExtractionError("Neither wrist nor elbow landmarks are available.")

    def _calculate_angle(
        self,
        a: tuple[float, float],
        b: tuple[float, float],
        c: tuple[float, float],
    ) -> float:
        """
        Interior angle at vertex *b* in degrees.

        Uses the dot-product formula:
        ``cos θ = (BA · BC) / (|BA| |BC|)``

        Returns a value in [0°, 180°].
        """
        ba = (a[0] - b[0], a[1] - b[1])
        bc = (c[0] - b[0], c[1] - b[1])
        dot = ba[0] * bc[0] + ba[1] * bc[1]
        mag_ba = math.hypot(*ba)
        mag_bc = math.hypot(*bc)
        if mag_ba == 0 or mag_bc == 0:
            return 0.0
        cos_theta = max(-1.0, min(1.0, dot / (mag_ba * mag_bc)))
        return math.degrees(math.acos(cos_theta))

    def _draw_overlay(
        self,
        frame: np.ndarray,
        pose_frame: Optional[dict],
        history: list[dict],
        frame_w: int,
        frame_h: int,
    ) -> np.ndarray:
        """
        Annotate *frame* with:

        1. MediaPipe skeleton overlay
        2. Bar path trail (last ``OVERLAY_TRAIL_LENGTH`` positions), colour-coded
           by velocity using a jet-like gradient (blue→green→red)
        3. Joint angle text labels
        4. Phase label (if available in the most recent history entry)
        5. Velocity readout in the top-left corner

        Returns the annotated frame (BGR).
        """
        if pose_frame is None:
            return frame

        results = pose_frame.get("_pose_results")
        if results and results.pose_landmarks:
            self._mp_draw.draw_landmarks(
                frame,
                results.pose_landmarks,
                self._mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=self._mp_styles.get_default_pose_landmarks_style(),
            )

        # --- Bar path trail ---
        trail = [
            h for h in history[-OVERLAY_TRAIL_LENGTH:]
            if "bar_x_px" in h and "bar_y_px" in h
        ]
        if len(trail) >= 2:
            # Collect (x_px, y_px_screen) tuples — re-invert y for screen drawing
            pts = [
                (int(h["bar_x_px"]), int(frame_h - h["bar_y_px"]))
                for h in trail
            ]
            # Estimate per-segment speed for colour mapping
            # Use finite differences of bar_y_m where available
            speeds = []
            for i in range(len(trail)):
                if i == 0:
                    speed = 0.0
                else:
                    dt = trail[i]["timestamp_s"] - trail[i - 1]["timestamp_s"]
                    if dt > 0:
                        dy = trail[i]["bar_y_m"] - trail[i - 1]["bar_y_m"]
                        speed = abs(dy / dt)
                    else:
                        speed = 0.0
                speeds.append(speed)

            for i in range(1, len(pts)):
                t = (speeds[i] - VELOCITY_COLORMAP_MIN) / (
                    VELOCITY_COLORMAP_MAX - VELOCITY_COLORMAP_MIN + 1e-9
                )
                t = max(0.0, min(1.0, t))
                color = self._velocity_to_bgr(t)
                alpha = 0.4 + 0.6 * (i / len(pts))  # fade older segments
                cv2.line(frame, pts[i - 1], pts[i], color, thickness=3)

        # --- Joint angle labels ---
        landmarks = pose_frame.get("_landmarks", {})
        label_pairs = [
            ("knee_left",  "LEFT_KNEE"),
            ("knee_right", "RIGHT_KNEE"),
            ("hip_left",   "LEFT_HIP"),
            ("hip_right",  "RIGHT_HIP"),
        ]
        for angle_key, lm_name in label_pairs:
            angle_val = pose_frame.get(angle_key)
            if angle_val is not None and not math.isnan(angle_val) and lm_name in landmarks:
                lx, ly = landmarks[lm_name]
                screen_y = int(frame_h - ly)
                cv2.putText(
                    frame,
                    f"{angle_val:.0f}°",
                    (int(lx) + 5, screen_y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

        # --- Velocity readout ---
        if len(history) >= 2:
            prev = history[-2]
            curr = pose_frame
            dt = curr["timestamp_s"] - prev["timestamp_s"]
            if dt > 0:
                vy = (curr["bar_y_m"] - prev["bar_y_m"]) / dt
                direction = "↑" if vy >= 0 else "↓"
                cv2.putText(
                    frame,
                    f"Vel: {abs(vy):.2f} m/s {direction}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 180),
                    2,
                    cv2.LINE_AA,
                )

        # --- Fallback landmark warning ---
        if pose_frame.get("used_fallback_landmarks"):
            cv2.putText(
                frame,
                "! Wrist occluded — using elbow proxy",
                (10, frame_h - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 100, 255),
                1,
                cv2.LINE_AA,
            )

        return frame

    @staticmethod
    def _velocity_to_bgr(t: float) -> tuple[int, int, int]:
        """
        Map normalised velocity *t* ∈ [0, 1] to a BGR colour.
        0 → blue (slow), 0.5 → green (mid), 1 → red (fast).
        """
        if t < 0.5:
            s = t * 2.0
            b = int(255 * (1 - s))
            g = int(255 * s)
            r = 0
        else:
            s = (t - 0.5) * 2.0
            b = 0
            g = int(255 * (1 - s))
            r = int(255 * s)
        return (b, g, r)

    # ------------------------------------------------------------------
    # DataFrame assembly
    # ------------------------------------------------------------------

    def _build_kinematics_df(self, pose_frames: list[dict], fps: float) -> pd.DataFrame:
        """
        Assemble all per-frame dicts into the canonical KinematicsDF.

        Columns
        -------
        frame_idx, timestamp_s,
        bar_x_m, bar_y_m, ref_x_m,
        bar_vx_ms, bar_vy_ms, bar_speed_ms,
        knee_angle_left, knee_angle_right,
        hip_angle_left, hip_angle_right,
        ankle_angle_left, ankle_angle_right,
        visibility_ok
        """
        if not pose_frames:
            return pd.DataFrame()

        # Strip private keys before building DataFrame
        clean = [
            {k: v for k, v in pf.items() if not k.startswith("_")}
            for pf in pose_frames
        ]
        df = pd.DataFrame(clean).sort_values("frame_idx").reset_index(drop=True)

        dt = 1.0 / fps

        # Finite-difference velocity (central differences where possible)
        bar_y = df["bar_y_m"].to_numpy()
        bar_x = df["bar_x_m"].to_numpy()

        vy = np.gradient(bar_y, dt)
        vx = np.gradient(bar_x, dt)

        df["bar_vy_ms"] = vy
        df["bar_vx_ms"] = vx
        df["bar_speed_ms"] = np.hypot(vx, vy)

        return df


# ---------------------------------------------------------------------------
# Module-level video encoding helper
# ---------------------------------------------------------------------------

def encode_frames_to_base64_mp4(
    frames: list[np.ndarray],
    fps: float,
    max_dimension: int = 720,
) -> str:
    """
    Encode a list of BGR numpy frames to a base64 data URI (``data:video/mp4;base64,…``).

    The longer edge of the video is capped at *max_dimension* pixels to keep
    the payload manageable for the Dash front-end.

    Parameters
    ----------
    frames : list of np.ndarray
        BGR frames in display order.
    fps : float
        Frame rate of the source video.
    max_dimension : int
        Maximum pixel size for the longer edge (default 720).

    Returns
    -------
    str
        Data URI string suitable for setting as ``html.Video`` ``src``.

    Raises
    ------
    VideoEncodingError
        If cv2.VideoWriter produces an empty or corrupt file.
    """
    if not frames:
        raise VideoEncodingError("No frames provided for encoding.")

    h, w = frames[0].shape[:2]
    scale = min(1.0, max_dimension / max(h, w))
    out_w = int(w * scale) & ~1  # ensure even dimensions for H.264
    out_h = int(h * scale) & ~1

    # Attempt MP4 with H.264 codec
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(tmp_path, fourcc, fps, (out_w, out_h))
        if not writer.isOpened():
            raise VideoEncodingError("cv2.VideoWriter failed to open with mp4v codec.")

        for frame in frames:
            resized = cv2.resize(frame, (out_w, out_h)) if scale < 1.0 else frame
            writer.write(resized)
        writer.release()

        file_size = os.path.getsize(tmp_path)
        if file_size < 1024:
            raise VideoEncodingError(
                f"Encoded video is suspiciously small ({file_size} bytes). "
                "The mp4v codec may not be available on this system. "
                "Ensure OpenCV was built with codec support."
            )

        with open(tmp_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")

        return f"data:video/mp4;base64,{b64}"

    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
