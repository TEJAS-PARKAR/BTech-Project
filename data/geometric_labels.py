"""
Ground-Truth Geometric Label Generation Module
===============================================
Computes exact physical geometric measurements and risk labels for
two-component mechanical joints (starting with shaft-in-hole).

Important Design Notes:
  - Thresholds are configurable and expressed in consistent physical units (mm, deg).
  - Geometric interference/clearance/alignment indicators are distinct from
    actual physical assembly failure (no calibrated failure probability is claimed).
  - Raw geometric measurements are always stored alongside derived risk labels.
  - Joint-family specific: do not apply one universal formula across unrelated joint types.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict
import math


@dataclass
class ShaftHoleThresholds:
    """
    Configurable acceptance thresholds for a cylindrical shaft-in-hole joint.
    All linear dimensions are in millimeters (mm); angles in degrees (deg).
    """
    # Diametral clearance C = D_hole - D_shaft
    nominal_clearance_max_mm: float = 0.10     # Acceptable upper bound for nominal fit
    excess_clearance_high_mm: float = 0.50     # Clearance >= this -> clearance_risk = 1.0

    # Penetration / interference
    interference_high_mm: float = 0.25         # Radial penetration >= this -> interference_risk = 1.0

    # Alignment tolerances
    axis_displacement_high_mm: float = 0.50    # Lateral offset >= this -> offset_component = 1.0
    angular_deviation_high_deg: float = 3.0    # Tilt angle >= this -> angle_component = 1.0

    # Engagement depth ratio (engagement_depth / hole_depth)
    min_engagement_ratio: float = 0.40         # Below this adds alignment/fit concern

    # Overall risk score category boundaries (Low < low_max <= Medium < medium_max <= High)
    low_max: float = 0.33
    medium_max: float = 0.66


@dataclass
class ShaftHoleGeometryParams:
    """Physical parameters of a generated shaft-in-hole assembly (in mm / deg)."""
    shaft_diameter_mm: float
    hole_diameter_mm: float
    shaft_length_mm: float
    hole_depth_mm: float
    housing_outer_diameter_mm: float
    lateral_offset_mm: float
    angular_misalignment_deg: float
    engagement_depth_mm: float


def compute_shaft_hole_measurements(params: ShaftHoleGeometryParams) -> Dict[str, float]:
    """
    Compute exact geometric measurements from shaft-in-hole CAD parameters.
    """
    diametral_clearance = params.hole_diameter_mm - params.shaft_diameter_mm
    radial_clearance = diametral_clearance / 2.0
    diametral_interference = max(0.0, -diametral_clearance)

    # Effective radial excursion of the shaft inside the bore due to offset + tilt
    half_eng = params.engagement_depth_mm / 2.0
    tilt_rad = math.radians(abs(params.angular_misalignment_deg))
    tilt_excursion = half_eng * math.sin(tilt_rad)
    effective_offset = abs(params.lateral_offset_mm) + tilt_excursion

    # Signed minimum radial gap inside the engaged region
    # Negative value indicates geometric penetration of shaft into bore wall
    signed_min_radial_gap = radial_clearance - effective_offset
    geometric_penetration = max(0.0, -signed_min_radial_gap)
    min_surface_separation = max(0.0, signed_min_radial_gap)

    engagement_ratio = (
        params.engagement_depth_mm / params.hole_depth_mm
        if params.hole_depth_mm > 0 else 0.0
    )

    return {
        "shaft_diameter_mm": float(params.shaft_diameter_mm),
        "hole_diameter_mm": float(params.hole_diameter_mm),
        "diametral_clearance_mm": float(diametral_clearance),
        "diametral_interference_mm": float(diametral_interference),
        "radial_clearance_mm": float(radial_clearance),
        "min_surface_separation_mm": float(min_surface_separation),
        "geometric_penetration_mm": float(geometric_penetration),
        "axis_displacement_mm": float(abs(params.lateral_offset_mm)),
        "angular_deviation_deg": float(abs(params.angular_misalignment_deg)),
        "engagement_depth_mm": float(params.engagement_depth_mm),
        "engagement_ratio": float(engagement_ratio),
    }


def compute_shaft_hole_labels(
    params: ShaftHoleGeometryParams,
    thresholds: ShaftHoleThresholds | None = None,
) -> Dict[str, float | int | Dict[str, float]]:
    """
    Compute ground-truth geometric risk indicators, uncalibrated overall fit-risk
    score, categorical risk level (0=Low, 1=Medium, 2=High), and raw measurements.
    """
    if thresholds is None:
        thresholds = ShaftHoleThresholds()

    meas = compute_shaft_hole_measurements(params)

    # 1. Interference risk [0, 1] from geometric penetration (includes diametral & offset/tilt wall contact)
    penetration = meas["geometric_penetration_mm"]
    interference_risk = min(1.0, max(0.0, penetration / thresholds.interference_high_mm))

    # 2. Clearance risk [0, 1] from excess positive diametral clearance
    excess_clearance = max(0.0, meas["diametral_clearance_mm"] - thresholds.nominal_clearance_max_mm)
    denom_clear = max(1e-6, thresholds.excess_clearance_high_mm - thresholds.nominal_clearance_max_mm)
    clearance_risk = min(1.0, excess_clearance / denom_clear)

    # 3. Alignment risk [0, 1] from axis displacement, angular deviation, and under-engagement
    disp_comp = min(1.0, meas["axis_displacement_mm"] / thresholds.axis_displacement_high_mm)
    ang_comp = min(1.0, meas["angular_deviation_deg"] / thresholds.angular_deviation_high_deg)
    eng_deficit = 0.0
    if meas["engagement_ratio"] < thresholds.min_engagement_ratio:
        eng_deficit = (thresholds.min_engagement_ratio - meas["engagement_ratio"]) / thresholds.min_engagement_ratio
    alignment_risk = min(1.0, 0.45 * disp_comp + 0.45 * ang_comp + 0.10 * eng_deficit)

    # 4. Overall geometric fit-risk score [0, 1] (NOT a calibrated physical failure probability)
    dominant_risk = max(interference_risk, 0.9 * clearance_risk, alignment_risk)
    weighted_avg = 0.40 * interference_risk + 0.25 * clearance_risk + 0.35 * alignment_risk
    overall_risk_score = min(1.0, max(0.0, 0.60 * dominant_risk + 0.40 * weighted_avg))

    # 5. Risk category: 0=Low, 1=Medium, 2=High
    if overall_risk_score < thresholds.low_max:
        risk_level = 0
    elif overall_risk_score < thresholds.medium_max:
        risk_level = 1
    else:
        risk_level = 2

    return {
        "interference_risk": float(interference_risk),
        "clearance_risk": float(clearance_risk),
        "alignment_risk": float(alignment_risk),
        "overall_risk_score": float(overall_risk_score),
        # Keep failure_prob alias for backward compatibility with existing model/scripts,
        # while clearly treating it as the uncalibrated overall_risk_score.
        "failure_prob": float(overall_risk_score),
        "risk_level": int(risk_level),
        "measurements": meas,
        "thresholds": asdict(thresholds),
    }
