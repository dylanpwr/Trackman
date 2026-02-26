"""
stats_engine.py — IronSight Biomechanics & Statistics Engine
=============================================================
All physics/math lives here: signal smoothing, phase segmentation, MPV
calculation, sticking-point detection, symmetry scoring, path efficiency,
force-velocity profile estimation, and the composite Lift Score.

Physics conventions
-------------------
* bar_y_m : float — height of bar in metres, **y increases upward**.
* bar_vy_ms : float — vertical bar velocity in m/s, positive = concentric (up).
* bar_vx_ms : float — horizontal bar velocity in m/s.
* MPV (Mean Propulsive Velocity) is defined per Gonzalez-Badillo (2010) as the
  mean vertical bar velocity during the propulsive sub-phase of the concentric
  phase, where the propulsive sub-phase is the interval in which the bar
  acceleration dv/dt ≥ 0 (i.e. the lifter is still accelerating the bar).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PLATE_DIAMETER_M: float = 0.45

SAVGOL_WINDOW: int = 11      # Must be odd; increased automatically if needed
SAVGOL_POLYORDER: int = 3

# Velocity deadband for phase detection (m/s)
PHASE_VELOCITY_THRESHOLD: float = 0.05

# A phase must persist at least this many frames to be labelled
MIN_PHASE_FRAMES: int = 5

# Reference MPV values for "elite" lifters — used to normalise velocity score
MPV_REFERENCE: dict[str, float] = {
    "squat":    0.80,
    "bench":    0.55,
    "deadlift": 0.70,
}

LIFT_SCORE_WEIGHTS: dict[str, float] = {
    "path":          0.40,
    "velocity":      0.30,
    "symmetry":      0.20,
    "phase_quality": 0.10,
}

# Phase label constants
PHASE_ECCENTRIC:     str = "eccentric"
PHASE_AMORTIZATION:  str = "amortization"
PHASE_CONCENTRIC:    str = "concentric"
PHASE_SETUP:         str = "setup"          # deadlift only


# ---------------------------------------------------------------------------
# Output dataclass
# ---------------------------------------------------------------------------

@dataclass
class AnalyticsResult:
    """
    Complete biomechanical analysis for one lift repetition.
    Returned by :func:`run_full_analysis`.
    """

    kinematics: pd.DataFrame
    """Smoothed KinematicsDF with added ``bar_vy_ms_smooth`` column."""

    mpv: float
    """Mean Propulsive Velocity in m/s (concentric propulsive sub-phase)."""

    peak_velocity: float
    """Peak vertical bar velocity during the concentric phase (m/s)."""

    phases: pd.DataFrame
    """
    Phase segmentation table.
    Columns: phase (str), start_frame (int), end_frame (int), duration_s (float).
    """

    sticking_point_frame: int
    """Frame index of the minimum concentric velocity (sticking point)."""

    sticking_point_velocity: float
    """bar_vy_ms at the sticking point (m/s)."""

    lift_score: float
    """Composite score 0–100."""

    score_breakdown: dict
    """Sub-scores keyed by component name (path, velocity, symmetry, phase_quality)."""

    path_efficiency: float
    """Path efficiency 0–1 (1 = perfectly vertical bar path)."""

    symmetry_score: float
    """Bilateral symmetry score 0–1 averaged across all joint pairs."""

    force_velocity: pd.DataFrame
    """Relative force-velocity profile. Columns: velocity_ms, relative_force_au."""

    warnings: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class PhaseDetectionError(RuntimeError):
    """Raised when the required concentric phase cannot be identified."""


# ---------------------------------------------------------------------------
# Signal processing
# ---------------------------------------------------------------------------

def smooth_kinematics(
    df: pd.DataFrame,
    fps: float,
    window_length: int = SAVGOL_WINDOW,
    polyorder: int = SAVGOL_POLYORDER,
) -> pd.DataFrame:
    """
    Apply Savitzky-Golay smoothing to bar position and joint-angle columns,
    then recompute ``bar_vy_ms`` as the analytic first derivative.

    The Savitzky-Golay filter with ``deriv=1, delta=dt`` gives a smoothed
    velocity estimate without a second finite-difference pass, reducing
    noise amplification:

    .. math::
        \\hat{v}(t) = \\mathrm{SavGol}_{w, p, \\mathrm{deriv}=1}\\left(y(t)\\right) / \\Delta t

    Parameters
    ----------
    df : pd.DataFrame
        Raw KinematicsDF from ``analyzer.py``.
    fps : float
        Frame rate (Hz).
    window_length : int
        Savitzky-Golay window (must be odd; auto-adjusted if even or too large).
    polyorder : int
        Polynomial order for fitting (must be < window_length).

    Returns
    -------
    pd.DataFrame
        Copy of *df* with added smoothed columns and updated ``bar_vy_ms``.
    """
    df = df.copy()
    n = len(df)
    dt = 1.0 / fps

    # Ensure window_length is valid
    if window_length % 2 == 0:
        window_length += 1
    window_length = min(window_length, n if n % 2 == 1 else n - 1)
    window_length = max(window_length, polyorder + 2 if (polyorder + 2) % 2 == 1 else polyorder + 3)

    if n < 5:
        logger.warning("Too few frames (%d) for meaningful smoothing.", n)
        df["bar_y_m_smooth"] = df["bar_y_m"]
        return df

    # Smooth bar vertical position
    y_raw = df["bar_y_m"].to_numpy()
    y_smooth = savgol_filter(y_raw, window_length, polyorder, mode="nearest")
    df["bar_y_m_smooth"] = y_smooth

    # Smoothed velocity via analytic derivative (avoids double-differentiation noise)
    vy_smooth = savgol_filter(y_raw, window_length, polyorder, deriv=1, delta=dt, mode="nearest")
    df["bar_vy_ms"] = vy_smooth  # replace raw finite-difference values

    # Smooth bar horizontal position
    if "bar_x_m" in df.columns:
        x_raw = df["bar_x_m"].to_numpy()
        x_smooth = savgol_filter(x_raw, window_length, polyorder, mode="nearest")
        df["bar_x_m_smooth"] = x_smooth
        vx_smooth = savgol_filter(x_raw, window_length, polyorder, deriv=1, delta=dt, mode="nearest")
        df["bar_vx_ms"] = vx_smooth

    df["bar_speed_ms"] = np.hypot(df["bar_vy_ms"].to_numpy(), df.get("bar_vx_ms", pd.Series(0.0, index=df.index)).to_numpy())

    # Smooth joint angle columns
    angle_cols = [c for c in df.columns if "angle" in c]
    for col in angle_cols:
        raw = df[col].to_numpy()
        if np.isnan(raw).any():
            # Interpolate NaNs before smoothing
            mask = ~np.isnan(raw)
            if mask.sum() < 2:
                continue
            raw = np.interp(np.arange(len(raw)), np.where(mask)[0], raw[mask])
        df[col] = savgol_filter(raw, window_length, polyorder, mode="nearest")

    return df


# ---------------------------------------------------------------------------
# Phase detection
# ---------------------------------------------------------------------------

def detect_phases(
    df: pd.DataFrame,
    fps: float,
    velocity_threshold: float = PHASE_VELOCITY_THRESHOLD,
    min_phase_frames: int = MIN_PHASE_FRAMES,
    lift_type: str = "squat",
) -> pd.DataFrame:
    """
    Segment the lift into movement phases using the sign of ``bar_vy_ms``.

    Algorithm
    ---------
    1. Assign a sign label to each frame: ``-1`` (eccentric), ``0``
       (amortization), ``+1`` (concentric).
    2. Run-length encode the sign array.
    3. Merge short segments (< *min_phase_frames*) into their longer neighbour.
    4. Map sign labels to phase names.
    5. For deadlift: the first segment is re-labelled ``"setup"`` regardless
       of sign (the initial pull-slack phase).

    Parameters
    ----------
    df : pd.DataFrame
        KinematicsDF with smoothed ``bar_vy_ms``.
    fps : float
        Frame rate (Hz).
    velocity_threshold : float
        Velocity deadband in m/s; frames with ``|vy| < threshold`` are labelled
        amortization.
    min_phase_frames : int
        Minimum contiguous frames required to form a distinct phase.
    lift_type : str
        ``"squat"``, ``"bench"``, or ``"deadlift"``.

    Returns
    -------
    pd.DataFrame
        Columns: phase, start_frame, end_frame, duration_s.
    """
    if df.empty or "bar_vy_ms" not in df.columns:
        raise PhaseDetectionError("KinematicsDF is empty or missing bar_vy_ms column.")

    vy = df["bar_vy_ms"].to_numpy()
    frames = df["frame_idx"].to_numpy()

    # --- Step 1: sign label per frame ---
    signs = np.where(vy > velocity_threshold, 1,
            np.where(vy < -velocity_threshold, -1, 0))

    # --- Step 2: run-length encode ---
    segments: list[tuple[int, int, int]] = []  # (sign, start_idx, end_idx)
    if len(signs) == 0:
        raise PhaseDetectionError("No frames available for phase detection.")

    current_sign = signs[0]
    start = 0
    for i in range(1, len(signs)):
        if signs[i] != current_sign:
            segments.append((current_sign, start, i - 1))
            current_sign = signs[i]
            start = i
    segments.append((current_sign, start, len(signs) - 1))

    # --- Step 3: merge short segments ---
    merged = _merge_short_segments(segments, min_phase_frames)

    # --- Step 4: map signs to phase names ---
    sign_to_phase = {-1: PHASE_ECCENTRIC, 0: PHASE_AMORTIZATION, 1: PHASE_CONCENTRIC}

    rows = []
    for i, (sign, s_idx, e_idx) in enumerate(merged):
        phase_name = sign_to_phase[sign]

        # Deadlift special case: relabel first segment as "setup"
        if lift_type == "deadlift" and i == 0:
            phase_name = PHASE_SETUP

        start_frame = int(frames[s_idx])
        end_frame = int(frames[e_idx])
        duration_s = (e_idx - s_idx + 1) / fps
        rows.append({
            "phase": phase_name,
            "start_frame": start_frame,
            "end_frame": end_frame,
            "start_idx": s_idx,
            "end_idx": e_idx,
            "duration_s": round(duration_s, 4),
        })

    phases_df = pd.DataFrame(rows)
    return phases_df


def _merge_short_segments(
    segments: list[tuple[int, int, int]],
    min_frames: int,
) -> list[tuple[int, int, int]]:
    """
    Repeatedly merge segments shorter than *min_frames* into their
    dominant neighbour until all segments meet the minimum length.
    """
    segs = list(segments)
    changed = True
    while changed:
        changed = False
        new_segs: list[tuple[int, int, int]] = []
        i = 0
        while i < len(segs):
            sign, s, e = segs[i]
            length = e - s + 1
            if length < min_frames and len(segs) > 1:
                if i == 0:
                    # Merge forward
                    _, ns, ne = segs[i + 1]
                    segs[i + 1] = (segs[i + 1][0], s, ne)
                else:
                    # Merge backward
                    ps, ps_s, ps_e = new_segs[-1]
                    new_segs[-1] = (ps, ps_s, e)
                changed = True
                i += 1
                continue
            new_segs.append((sign, s, e))
            i += 1
        segs = new_segs
    return segs


# ---------------------------------------------------------------------------
# MPV and Peak Velocity
# ---------------------------------------------------------------------------

def compute_mpv(
    df: pd.DataFrame,
    phases: pd.DataFrame,
    fps: float,
) -> tuple[float, float]:
    """
    Compute Mean Propulsive Velocity (MPV) and Peak Velocity.

    MPV is the mean ``bar_vy_ms`` during the **propulsive sub-phase** of the
    concentric phase.  The propulsive sub-phase begins at the start of the
    concentric phase and ends when bar acceleration becomes negative
    (i.e. ``dv/dt < 0``), meaning the lifter has begun decelerating.

    .. math::
        \\mathrm{MPV} = \\frac{1}{N_{prop}} \\sum_{t \\in \\mathrm{propulsive}} v_y(t)

    Parameters
    ----------
    df : pd.DataFrame
        Smoothed KinematicsDF.
    phases : pd.DataFrame
        Output of :func:`detect_phases`.
    fps : float
        Frame rate (Hz).

    Returns
    -------
    tuple[float, float]
        ``(mpv, peak_velocity)`` in m/s.

    Raises
    ------
    PhaseDetectionError
        If no concentric phase is found in *phases*.
    """
    conc_rows = phases[phases["phase"] == PHASE_CONCENTRIC]
    if conc_rows.empty:
        raise PhaseDetectionError("No concentric phase detected. Cannot compute MPV.")

    conc = conc_rows.iloc[0]
    conc_df = df[
        (df["frame_idx"] >= conc["start_frame"]) &
        (df["frame_idx"] <= conc["end_frame"])
    ].copy()

    if conc_df.empty:
        raise PhaseDetectionError("Concentric phase frames not found in KinematicsDF.")

    vy = conc_df["bar_vy_ms"].to_numpy()
    peak_velocity = float(np.max(vy))

    # Propulsive sub-phase: dv/dt >= 0
    dt = 1.0 / fps
    accel = np.gradient(vy, dt)
    propulsive_mask = accel >= 0

    if propulsive_mask.sum() == 0:
        # Fall back to full concentric if propulsive sub-phase cannot be isolated
        logger.warning("Could not identify propulsive sub-phase; using full concentric for MPV.")
        mpv = float(np.mean(vy))
    else:
        mpv = float(np.mean(vy[propulsive_mask]))

    return mpv, peak_velocity


# ---------------------------------------------------------------------------
# Sticking point
# ---------------------------------------------------------------------------

def find_sticking_point(
    df: pd.DataFrame,
    phases: pd.DataFrame,
) -> tuple[int, float]:
    """
    Find the **sticking point**: the frame with the minimum ``bar_vy_ms``
    during the concentric phase.

    Returns
    -------
    tuple[int, float]
        ``(frame_idx, velocity_ms)``.  Returns ``(-1, 0.0)`` if no concentric
        phase is found.
    """
    conc_rows = phases[phases["phase"] == PHASE_CONCENTRIC]
    if conc_rows.empty:
        return -1, 0.0

    conc = conc_rows.iloc[0]
    conc_df = df[
        (df["frame_idx"] >= conc["start_frame"]) &
        (df["frame_idx"] <= conc["end_frame"])
    ]

    if conc_df.empty:
        return -1, 0.0

    min_idx = conc_df["bar_vy_ms"].idxmin()
    frame_idx = int(conc_df.loc[min_idx, "frame_idx"])
    velocity = float(conc_df.loc[min_idx, "bar_vy_ms"])
    return frame_idx, velocity


# ---------------------------------------------------------------------------
# Symmetry scoring
# ---------------------------------------------------------------------------

def compute_symmetry_score(
    df: pd.DataFrame,
    frame_height: int,
) -> tuple[float, pd.Series]:
    """
    Compute bilateral symmetry score from joint height differences.

    For each bilateral pair ``(left, right)``, the per-frame asymmetry is:

    .. math::
        a_t = \\frac{|y_{\\mathrm{left},t} - y_{\\mathrm{right},t}|}{H_{\\mathrm{frame}}}

    where ``H_frame`` is the frame height in pixels (used for normalisation).
    The symmetry score for a pair is ``1 - mean(a_t)``.  The overall score
    is the mean across all pairs.

    Parameters
    ----------
    df : pd.DataFrame
        KinematicsDF with ``sym_*_dy_px`` columns produced by ``analyzer.py``.
    frame_height : int
        Frame height in pixels (normalisation factor).

    Returns
    -------
    tuple[float, pd.Series]
        ``(overall_symmetry_score, per_frame_symmetry_series)``.
    """
    sym_cols = [c for c in df.columns if c.startswith("sym_") and c.endswith("_dy_px")]

    if not sym_cols:
        logger.warning("No symmetry columns found in KinematicsDF; returning 1.0.")
        return 1.0, pd.Series(1.0, index=df.index)

    pair_scores: list[float] = []
    for col in sym_cols:
        normalised = df[col] / max(frame_height, 1)
        pair_scores.append(1.0 - float(normalised.mean()))

    overall = max(0.0, min(1.0, float(np.mean(pair_scores))))

    # Per-frame: mean normalised asymmetry across all pairs
    combined = df[sym_cols].mean(axis=1) / max(frame_height, 1)
    per_frame = (1.0 - combined).clip(0.0, 1.0)
    per_frame.index = df.index

    return overall, per_frame


# ---------------------------------------------------------------------------
# Path efficiency
# ---------------------------------------------------------------------------

def compute_path_efficiency(
    df: pd.DataFrame,
    lift_type: str,
) -> float:
    """
    Compute how straight (vertical) the bar path was.

    Ideal bar path: zero horizontal deviation from the reference point at all
    times.  Path efficiency is defined as:

    .. math::
        E = 1 - \\text{clip}\\left(
            \\frac{\\sum_t |x_{\\mathrm{bar},t} - x_{\\mathrm{ref}}|}{N \\cdot R}
            , 0, 1\\right)

    where ``R`` is the vertical range of the bar (max − min ``bar_y_m``) and
    ``N`` is the number of frames.  A perfectly vertical path gives ``E = 1``.

    Parameters
    ----------
    df : pd.DataFrame
        KinematicsDF with ``bar_x_m`` and ``ref_x_m``.
    lift_type : str
        Not currently used; reserved for lift-specific reference adjustments.

    Returns
    -------
    float
        Path efficiency in [0, 1].
    """
    if "ref_x_m" not in df.columns or "bar_x_m" not in df.columns:
        return 1.0

    ref_x = df["ref_x_m"].mean()
    bar_x = df.get("bar_x_m_smooth", df["bar_x_m"])
    bar_y = df.get("bar_y_m_smooth", df["bar_y_m"])

    deviations = (bar_x - ref_x).abs()
    total_deviation = deviations.sum()

    vertical_range = bar_y.max() - bar_y.min()
    if vertical_range < 0.01:  # degenerate case (no movement)
        return 1.0

    n = len(df)
    normalised = total_deviation / (n * vertical_range)
    efficiency = float(np.clip(1.0 - normalised, 0.0, 1.0))
    return efficiency


# ---------------------------------------------------------------------------
# Force-velocity profile
# ---------------------------------------------------------------------------

def estimate_force_velocity_profile(
    df: pd.DataFrame,
    phases: pd.DataFrame,
    fps: float,
) -> pd.DataFrame:
    """
    Build a relative force-velocity profile from the concentric phase.

    True force requires a load cell.  Here we estimate a dimensionless
    relative force proxy using Newton's second law:

    .. math::
        F_{\\mathrm{rel}}(t) \\propto \\frac{\\mathrm{d}v_y}{\\mathrm{d}t} + g_{\\mathrm{norm}}

    where ``g_norm`` is a normalised gravitational term (set to 1.0 so the
    baseline is meaningful even without mass).  The result is in arbitrary
    units (a.u.) and is useful for plotting the characteristic force-velocity
    relationship.

    Parameters
    ----------
    df : pd.DataFrame
        Smoothed KinematicsDF.
    phases : pd.DataFrame
        Phase table from :func:`detect_phases`.
    fps : float
        Frame rate (Hz).

    Returns
    -------
    pd.DataFrame
        Columns: ``velocity_ms``, ``relative_force_au``.
        Rows correspond to the concentric phase only, with obvious noise
        spikes (> 3σ from rolling mean) removed.
    """
    conc_rows = phases[phases["phase"] == PHASE_CONCENTRIC]
    if conc_rows.empty:
        return pd.DataFrame(columns=["velocity_ms", "relative_force_au"])

    conc = conc_rows.iloc[0]
    conc_df = df[
        (df["frame_idx"] >= conc["start_frame"]) &
        (df["frame_idx"] <= conc["end_frame"]) &
        (df.get("visibility_ok", pd.Series(True, index=df.index)))
    ].copy()

    if len(conc_df) < 3:
        return pd.DataFrame(columns=["velocity_ms", "relative_force_au"])

    dt = 1.0 / fps
    vy = conc_df["bar_vy_ms"].to_numpy()
    accel = np.gradient(vy, dt)

    G_NORM = 1.0  # Normalised gravitational baseline (dimensionless)
    force_rel = accel + G_NORM

    # Remove noise spikes
    rolling_mean = pd.Series(force_rel).rolling(window=5, center=True, min_periods=1).mean()
    rolling_std = pd.Series(force_rel).rolling(window=5, center=True, min_periods=1).std().fillna(0)
    spike_mask = np.abs(force_rel - rolling_mean.to_numpy()) <= 3 * rolling_std.to_numpy()

    fv_df = pd.DataFrame({
        "velocity_ms":       vy[spike_mask],
        "relative_force_au": force_rel[spike_mask],
    }).sort_values("velocity_ms").reset_index(drop=True)

    return fv_df


# ---------------------------------------------------------------------------
# Lift score
# ---------------------------------------------------------------------------

def compute_lift_score(
    path_efficiency: float,
    mpv: float,
    symmetry_score: float,
    lift_type: str,
    mpv_reference: Optional[dict[str, float]] = None,
) -> tuple[float, dict]:
    """
    Compute a composite Lift Score (0–100) from four sub-components.

    .. math::
        S = 100 \\times \\left(
            w_{\\mathrm{path}} \\cdot E_{\\mathrm{path}} +
            w_{\\mathrm{vel}} \\cdot S_{\\mathrm{vel}} +
            w_{\\mathrm{sym}} \\cdot S_{\\mathrm{sym}} +
            w_{\\mathrm{phase}} \\cdot S_{\\mathrm{phase}}
        \\right)

    Parameters
    ----------
    path_efficiency : float
        From :func:`compute_path_efficiency`. Range [0, 1].
    mpv : float
        Mean Propulsive Velocity in m/s.
    symmetry_score : float
        From :func:`compute_symmetry_score`. Range [0, 1].
    lift_type : str
        Used to look up the reference MPV for velocity scoring.
    mpv_reference : dict, optional
        Override reference MPV values. Defaults to :data:`MPV_REFERENCE`.

    Returns
    -------
    tuple[float, dict]
        ``(lift_score_0_to_100, score_breakdown_dict)``.
    """
    ref = mpv_reference or MPV_REFERENCE
    ref_mpv = ref.get(lift_type, 0.75)

    velocity_score = float(np.clip(mpv / ref_mpv, 0.0, 1.0))
    # Phase quality: penalise if MPV < 0.3 m/s (near-failure)
    phase_quality_score = float(np.clip((mpv - 0.20) / (ref_mpv - 0.20), 0.0, 1.0))

    breakdown = {
        "path":          round(path_efficiency, 4),
        "velocity":      round(velocity_score, 4),
        "symmetry":      round(symmetry_score, 4),
        "phase_quality": round(phase_quality_score, 4),
    }

    raw_score = (
        LIFT_SCORE_WEIGHTS["path"]          * path_efficiency +
        LIFT_SCORE_WEIGHTS["velocity"]      * velocity_score +
        LIFT_SCORE_WEIGHTS["symmetry"]      * symmetry_score +
        LIFT_SCORE_WEIGHTS["phase_quality"] * phase_quality_score
    )

    lift_score = float(np.clip(raw_score * 100.0, 0.0, 100.0))
    return lift_score, breakdown


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def run_full_analysis(
    kinematics_raw: pd.DataFrame,
    fps: float,
    lift_type: str,
    frame_height: int,
    calibration_m_per_px: float,
) -> AnalyticsResult:
    """
    Orchestrate the complete biomechanical pipeline.

    Calling order
    -------------
    1. :func:`smooth_kinematics`
    2. :func:`detect_phases`
    3. :func:`compute_mpv`
    4. :func:`find_sticking_point`
    5. :func:`compute_symmetry_score`
    6. :func:`compute_path_efficiency`
    7. :func:`estimate_force_velocity_profile`
    8. :func:`compute_lift_score`

    :class:`PhaseDetectionError` is caught and causes graceful degradation:
    MPV / sticking point are set to 0.0 / -1, and warnings are surfaced.

    Parameters
    ----------
    kinematics_raw : pd.DataFrame
        Raw KinematicsDF from ``analyzer.py``.
    fps : float
        Frame rate (Hz).
    lift_type : str
        ``"squat"``, ``"bench"``, or ``"deadlift"``.
    frame_height : int
        Video frame height in pixels (for symmetry normalisation).
    calibration_m_per_px : float
        Metres-per-pixel scalar (stored for reference; not used in this
        function directly since the DataFrame is already in metres).

    Returns
    -------
    AnalyticsResult
    """
    warnings: list[str] = []

    if kinematics_raw.empty:
        raise ValueError("kinematics_raw DataFrame is empty.")

    # 1. Smooth
    kinematics = smooth_kinematics(kinematics_raw, fps)

    # 2. Phase detection
    try:
        phases = detect_phases(kinematics, fps, lift_type=lift_type)
    except PhaseDetectionError as exc:
        warnings.append(f"Phase detection failed: {exc}. Analytics will be partial.")
        phases = pd.DataFrame(columns=["phase", "start_frame", "end_frame", "duration_s"])

    # 3. MPV + peak velocity
    mpv, peak_velocity = 0.0, 0.0
    try:
        mpv, peak_velocity = compute_mpv(kinematics, phases, fps)
    except PhaseDetectionError as exc:
        warnings.append(f"MPV calculation failed: {exc}")

    # 4. Sticking point
    sticking_frame, sticking_velocity = find_sticking_point(kinematics, phases)

    # 5. Symmetry
    symmetry_score, _ = compute_symmetry_score(kinematics, frame_height)

    # 6. Path efficiency
    path_efficiency = compute_path_efficiency(kinematics, lift_type)

    # 7. Force-velocity profile
    fv_df = estimate_force_velocity_profile(kinematics, phases, fps)

    # 8. Lift score
    lift_score, score_breakdown = compute_lift_score(
        path_efficiency, mpv, symmetry_score, lift_type
    )

    return AnalyticsResult(
        kinematics=kinematics,
        mpv=round(mpv, 3),
        peak_velocity=round(peak_velocity, 3),
        phases=phases,
        sticking_point_frame=sticking_frame,
        sticking_point_velocity=round(sticking_velocity, 3),
        lift_score=round(lift_score, 1),
        score_breakdown=score_breakdown,
        path_efficiency=round(path_efficiency, 4),
        symmetry_score=round(symmetry_score, 4),
        force_velocity=fv_df,
        warnings=warnings,
    )
