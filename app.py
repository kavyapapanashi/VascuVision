"""VascuVision Clinical Cardiovascular Risk Assessment & Lifestyle Simulator."""

from __future__ import annotations

from datetime import datetime
import html
import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
SCALER_PATH = MODELS_DIR / "scaler.joblib"
METRICS_PATH = MODELS_DIR / "model_metrics.json"

CHEST_PAIN_LABELS: dict[int, str] = {
    0: "Asymptomatic (No Chest Pain)",
    1: "Non-Anginal Pain",
    2: "Atypical Angina",
    3: "Typical Angina",
}

LAB_LEVEL_LABELS: dict[int, str] = {
    1: "Normal",
    2: "Above Normal",
    3: "Well Above Normal",
}


st.set_page_config(
    page_title="VascuVision | Clinical CVD Risk Intelligence",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_data
def load_metrics() -> dict[str, Any]:
    """Load model metrics, exact feature ordering, and continuous column list."""
    with METRICS_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def load_model_artifacts() -> tuple[Any, Any, shap.TreeExplainer]:
    """Load production XGBoost model, fitted scaler, and SHAP TreeExplainer."""
    model = joblib.load(BEST_MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    explainer = shap.TreeExplainer(model)
    return model, scaler, explainer


def compute_derived_features(
    age_years: int,
    height_cm: float,
    weight_kg: float,
    systolic_bp: int,
    diastolic_bp: int,
) -> dict[str, float | int]:
    """Compute the exact 4 engineered clinical features matching Phase 1."""
    bmi = round(float(weight_kg) / ((float(height_cm) / 100.0) ** 2), 2)
    pulse_pressure = int(systolic_bp - diastolic_bp)
    mean_arterial_pressure = round(float(diastolic_bp) + (pulse_pressure / 3.0), 2)
    return {
        "age_years": int(age_years),
        "bmi": bmi,
        "pulse_pressure": pulse_pressure,
        "map": mean_arterial_pressure,
    }


def build_feature_frames(
    patient: dict[str, Any],
    feature_names: list[str],
    continuous_features: list[str],
    scaler: Any,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float | int]]:
    """Construct raw and selectively scaled 23-feature DataFrames in exact schema order."""
    derived = compute_derived_features(
        age_years=int(patient["age_years"]),
        height_cm=float(patient["height"]),
        weight_kg=float(patient["weight"]),
        systolic_bp=int(patient["systolic_bp"]),
        diastolic_bp=int(patient["diastolic_bp"]),
    )

    cp_code = int(patient["chest_pain"])
    row: dict[str, float | int] = {
        "age_years": derived["age_years"],
        "gender": int(patient["gender"]),
        "height": float(patient["height"]),
        "weight": float(patient["weight"]),
        "bmi": derived["bmi"],
        "systolic_bp": int(patient["systolic_bp"]),
        "diastolic_bp": int(patient["diastolic_bp"]),
        "pulse_pressure": derived["pulse_pressure"],
        "map": derived["map"],
        "cholesterol": int(patient["cholesterol"]),
        "glucose": int(patient["glucose"]),
        "smoke": int(patient["smoke"]),
        "alco": int(patient["alco"]),
        "active": int(patient["active"]),
        "heart_rate": float(patient["heart_rate"]),
        "shortness_of_breath": int(patient["shortness_of_breath"]),
        "chronic_fatigue": int(patient["chronic_fatigue"]),
        "dizziness": int(patient["dizziness"]),
        "family_history": int(patient["family_history"]),
        "chest_pain_0": 1 if cp_code == 0 else 0,
        "chest_pain_1": 1 if cp_code == 1 else 0,
        "chest_pain_2": 1 if cp_code == 2 else 0,
        "chest_pain_3": 1 if cp_code == 3 else 0,
    }

    df_raw = pd.DataFrame([[row[col] for col in feature_names]], columns=feature_names)
    df_scaled = df_raw.copy()
    for col in continuous_features:
        df_scaled[col] = df_scaled[col].astype(float)
    df_scaled[continuous_features] = scaler.transform(df_raw[continuous_features])
    return df_raw, df_scaled, derived


def predict_risk(
    patient: dict[str, Any],
    model: Any,
    scaler: Any,
    metrics: dict[str, Any],
) -> tuple[float, float, pd.DataFrame, pd.DataFrame, dict[str, float | int]]:
    """Run Model B inference and compute Vascular Heart Age."""
    feature_names = metrics["feature_names"]
    continuous_features = metrics["continuous_features"]
    df_raw, df_scaled, derived = build_feature_frames(
        patient, feature_names, continuous_features, scaler
    )
    prob = float(model.predict_proba(df_scaled)[0, 1])
    risk_pct = round(prob * 100.0, 2)
    heart_age = round(float(patient["age_years"]) + (risk_pct - 30.0) / 3.0, 1)
    return risk_pct, heart_age, df_raw, df_scaled, derived


def classify_risk_tier(risk_pct: float) -> tuple[str, str, str]:
    """Return (tier_label, badge_color, narrative_guidance) for a risk percentage."""
    if risk_pct < 30.0:
        return (
            "Low Risk",
            "#0F766E",
            "Cardiometabolic profile falls within the lower-risk reference band. Maintain preventive habits and routine screening.",
        )
    if risk_pct < 60.0:
        return (
            "Moderate Risk",
            "#D97706",
            "Elevated cardiovascular risk indicators detected. Targeted blood pressure, lifestyle, and lipid management recommended.",
        )
    return (
        "High Risk",
        "#B91C1C",
        "High predicted cardiovascular event risk. Prioritize prompt clinical evaluation and aggressive risk-factor intervention.",
    )


def explain_patient_shap(
    patient: dict[str, Any],
    df_scaled: pd.DataFrame,
    explainer: shap.TreeExplainer,
    feature_names: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute local SHAP values and return plain-English Risk Escalators and Protective Shields."""
    raw_sv = explainer.shap_values(df_scaled)
    sv_arr = np.asarray(raw_sv)
    if sv_arr.ndim == 3:
        sv = sv_arr[0, :, 1]
    elif sv_arr.ndim == 2:
        sv = sv_arr[0]
    else:
        sv = sv_arr

    shap_map = {name: float(val) for name, val in zip(feature_names, sv)}

    # Combine mutually exclusive chest_pain_0..3 OHE columns into one exact net Shapley contribution
    cp_shap = sum(shap_map.get(f"chest_pain_{i}", 0.0) for i in range(4))
    cp_code = int(patient["chest_pain"])

    bmi_val = round(float(patient["weight"]) / ((float(patient["height"]) / 100.0) ** 2), 1)
    pp_val = int(patient["systolic_bp"]) - int(patient["diastolic_bp"])
    map_val = round(int(patient["diastolic_bp"]) + (pp_val / 3.0), 1)

    plain_labels: dict[str, tuple[str, str]] = {
        "age_years": ("Chronological Age", f"{int(patient['age_years'])} yrs"),
        "gender": ("Biological Sex", "Male" if int(patient["gender"]) == 1 else "Female"),
        "height": ("Stature", f"{int(patient['height'])} cm"),
        "weight": ("Body Weight", f"{float(patient['weight']):.1f} kg"),
        "bmi": ("Body Mass Index", f"{bmi_val:.1f} kg/m^2"),
        "systolic_bp": ("Systolic Blood Pressure", f"{int(patient['systolic_bp'])} mmHg"),
        "diastolic_bp": ("Diastolic Blood Pressure", f"{int(patient['diastolic_bp'])} mmHg"),
        "pulse_pressure": ("Pulse Pressure", f"{pp_val} mmHg"),
        "map": ("Mean Arterial Pressure", f"{map_val:.1f} mmHg"),
        "cholesterol": ("Cholesterol Level", LAB_LEVEL_LABELS[int(patient["cholesterol"])]),
        "glucose": ("Fasting Glucose", LAB_LEVEL_LABELS[int(patient["glucose"])]),
        "smoke": ("Smoking Status", "Active Smoker" if int(patient["smoke"]) == 1 else "Non-Smoker"),
        "alco": ("Alcohol Intake", "Regular Intake" if int(patient["alco"]) == 1 else "None / Minimal"),
        "active": (
            "Physical Activity",
            "Regularly Active" if int(patient["active"]) == 1 else "Sedentary",
        ),
        "heart_rate": ("Resting Heart Rate", f"{int(patient['heart_rate'])} BPM"),
        "shortness_of_breath": (
            "Shortness of Breath",
            "Reported" if int(patient["shortness_of_breath"]) == 1 else "Absent",
        ),
        "chronic_fatigue": (
            "Chronic Fatigue",
            "Reported" if int(patient["chronic_fatigue"]) == 1 else "Absent",
        ),
        "dizziness": ("Dizziness / Lightheadedness", "Reported" if int(patient["dizziness"]) == 1 else "Absent"),
        "family_history": (
            "Family CVD History",
            "Positive" if int(patient["family_history"]) == 1 else "None Reported",
        ),
    }

    contributions: list[dict[str, Any]] = [
        {
            "feature": "chest_pain",
            "label": "Chest Pain Profile",
            "value_str": CHEST_PAIN_LABELS[cp_code],
            "shap": cp_shap,
            "abs_shap": abs(cp_shap),
        }
    ]

    for feat, (label, val_str) in plain_labels.items():
        val = shap_map.get(feat, 0.0)
        contributions.append(
            {
                "feature": feat,
                "label": label,
                "value_str": val_str,
                "shap": val,
                "abs_shap": abs(val),
            }
        )

    escalators = sorted(
        [c for c in contributions if c["shap"] > 0.005],
        key=lambda x: x["shap"],
        reverse=True,
    )
    shields = sorted(
        [c for c in contributions if c["shap"] < -0.005],
        key=lambda x: x["shap"],
    )
    return escalators[:5], shields[:5]


def inject_theme_css(dark_mode: bool) -> None:
    """Apply the Clinical Teal Design System CSS (Light default + optional Dark Mode)."""
    if dark_mode:
        bg_main = "#0F172A"
        bg_surface = "#1E293B"
        bg_subtle = "#162032"
        text_primary = "#F1F5F9"
        text_heading = "#F8FAFC"
        text_muted = "#94A3B8"
        border_color = "rgba(148, 163, 184, 0.22)"
        accent = "#14B8A6"
        accent_dark = "#0F766E"
        accent_soft = "rgba(20, 184, 166, 0.14)"
        alert_bg = "rgba(185, 28, 28, 0.18)"
        alert_border = "rgba(248, 113, 113, 0.45)"
        alert_text = "#FCA5A5"
        input_bg = "#0F172A"
    else:
        bg_main = "#FFFFFF"
        bg_surface = "#FFFFFF"
        bg_subtle = "#F8FAFC"
        text_primary = "#1E293B"
        text_heading = "#1E293B"
        text_muted = "#475569"
        border_color = "#E2E8F0"
        accent = "#0F766E"
        accent_dark = "#115E59"
        accent_soft = "#F0FDFA"
        alert_bg = "#FEF2F2"
        alert_border = "#FECACA"
        alert_text = "#B91C1C"
        input_bg = "#F8FAFC"

    st.markdown(
        f"""
<style>
:root {{
    --vv-bg: {bg_main};
    --vv-surface: {bg_surface};
    --vv-subtle: {bg_subtle};
    --vv-text: {text_primary};
    --vv-heading: {text_heading};
    --vv-muted: {text_muted};
    --vv-border: {border_color};
    --vv-accent: {accent};
    --vv-accent-dark: {accent_dark};
    --vv-accent-soft: {accent_soft};
    --vv-danger: #B91C1C;
    --vv-alert-bg: {alert_bg};
    --vv-alert-border: {alert_border};
    --vv-alert-text: {alert_text};
}}

.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
    background-color: var(--vv-bg) !important;
    color: var(--vv-text) !important;
}}

[data-testid="stHeader"] {{
    background-color: transparent !important;
}}

.block-container {{
    padding-top: 1.25rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1320px !important;
}}

h1, h2, h3, h4, .vv-heading {{
    color: var(--vv-heading) !important;
    letter-spacing: -0.015em;
}}

p, label, span, div, [data-testid="stWidgetLabel"] p {{
    color: var(--vv-text);
}}

/* Bordered clinical cards */
[data-testid="stVerticalBlockBorderWrapper"] {{
    background-color: var(--vv-surface) !important;
    border: 1px solid var(--vv-border) !important;
    border-radius: 12px !important;
    padding: 0.9rem 1rem !important;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04) !important;
}}

/* Tabs with deep teal active underline */
[data-baseweb="tab-list"] {{
    gap: 1.5rem !important;
    border-bottom: 1px solid var(--vv-border) !important;
    padding-bottom: 0 !important;
}}

[data-baseweb="tab"] {{
    background-color: transparent !important;
    color: var(--vv-muted) !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    padding: 0.65rem 0.25rem !important;
}}

[data-baseweb="tab"][aria-selected="true"] {{
    color: var(--vv-accent) !important;
}}

[data-baseweb="tab-highlight"] {{
    background-color: #0F766E !important;
    height: 3px !important;
}}

/* Primary & Download buttons in Deep Teal */
.stButton > button, .stDownloadButton > button {{
    background-color: #0F766E !important;
    color: #FFFFFF !important;
    border: 1px solid #0F766E !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    padding: 0.5rem 1.1rem !important;
    transition: background-color 0.15s ease;
}}

.stButton > button:hover, .stDownloadButton > button:hover {{
    background-color: #115E59 !important;
    border-color: #115E59 !important;
    color: #FFFFFF !important;
}}

/* Inputs in dark/light mode */
[data-baseweb="select"] > div, [data-baseweb="input"] > div {{
    background-color: {input_bg} !important;
    border-color: var(--vv-border) !important;
    color: var(--vv-text) !important;
}}

[data-testid="stSlider"] [role="slider"] {{
    background-color: #0F766E !important;
    border-color: #0F766E !important;
}}

/* Top nav & Hero */
.vv-topbar {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.75rem 1.15rem;
    background: var(--vv-surface);
    border: 1px solid var(--vv-border);
    border-radius: 12px;
    margin-bottom: 1rem;
}}

.vv-brand {{
    display: flex;
    align-items: center;
    gap: 0.75rem;
}}

.vv-brand-title {{
    font-size: 1.15rem;
    font-weight: 700;
    color: var(--vv-heading);
    line-height: 1.2;
}}

.vv-brand-sub {{
    font-size: 0.78rem;
    color: var(--vv-muted);
}}

.vv-pill {{
    display: inline-block;
    padding: 0.25rem 0.65rem;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
    background: var(--vv-accent-soft);
    color: var(--vv-accent);
    border: 1px solid var(--vv-border);
}}

.vv-hero {{
    background: var(--vv-subtle);
    border: 1px solid var(--vv-border);
    border-left: 4px solid #0F766E;
    border-radius: 12px;
    padding: 1.15rem 1.35rem;
    margin-bottom: 1.25rem;
}}

.vv-hero-title {{
    font-size: 1.45rem;
    font-weight: 700;
    color: var(--vv-heading);
    margin: 0 0 0.35rem 0;
}}

.vv-hero-desc {{
    font-size: 0.93rem;
    color: var(--vv-muted);
    margin: 0;
    line-height: 1.5;
}}

.vv-kpi-strip {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.75rem;
    margin-top: 0.95rem;
}}

.vv-kpi-box {{
    background: var(--vv-surface);
    border: 1px solid var(--vv-border);
    border-radius: 10px;
    padding: 0.65rem 0.85rem;
}}

.vv-kpi-label {{
    font-size: 0.74rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--vv-muted);
    font-weight: 600;
}}

.vv-kpi-val {{
    font-size: 1.15rem;
    font-weight: 700;
    color: var(--vv-heading);
    margin-top: 0.15rem;
}}

.vv-card-header {{
    display: flex;
    align-items: center;
    gap: 0.5rem;
    font-size: 0.96rem;
    font-weight: 700;
    color: var(--vv-heading);
    padding-bottom: 0.45rem;
    margin-bottom: 0.65rem;
    border-bottom: 1px solid var(--vv-border);
}}

.vv-derived-row {{
    display: flex;
    gap: 0.6rem;
    flex-wrap: wrap;
    margin-top: 0.5rem;
}}

.vv-derived-chip {{
    background: var(--vv-subtle);
    border: 1px solid var(--vv-border);
    border-radius: 8px;
    padding: 0.35rem 0.65rem;
    font-size: 0.82rem;
    color: var(--vv-text);
}}

.vv-alert-high {{
    background: var(--vv-alert-bg);
    border: 1px solid var(--vv-alert-border);
    border-left: 4px solid #B91C1C;
    border-radius: 10px;
    padding: 0.75rem 0.95rem;
    color: var(--vv-alert-text);
    font-size: 0.88rem;
    margin-top: 0.65rem;
}}

.vv-alert-ok {{
    background: var(--vv-accent-soft);
    border: 1px solid var(--vv-border);
    border-left: 4px solid #0F766E;
    border-radius: 10px;
    padding: 0.75rem 0.95rem;
    color: var(--vv-text);
    font-size: 0.88rem;
    margin-top: 0.65rem;
}}

.vv-shap-row {{
    margin-bottom: 0.6rem;
}}

.vv-shap-meta {{
    display: flex;
    justify-content: space-between;
    font-size: 0.83rem;
    margin-bottom: 0.2rem;
}}

.vv-shap-track {{
    width: 100%;
    height: 7px;
    background: var(--vv-subtle);
    border-radius: 999px;
    overflow: hidden;
    border: 1px solid var(--vv-border);
}}

.vv-shap-fill-pos {{
    height: 100%;
    background: #B91C1C;
    border-radius: 999px;
}}

.vv-shap-fill-neg {{
    height: 100%;
    background: #0F766E;
    border-radius: 999px;
}}

@keyframes vv-ecg-sweep {{
    0% {{ stroke-dashoffset: 620; }}
    100% {{ stroke-dashoffset: 0; }}
}}

.vv-ecg-path {{
    stroke-dasharray: 620;
    stroke-dashoffset: 620;
    animation: vv-ecg-sweep var(--ecg-dur, 2.2s) linear infinite;
}}

.vv-bench-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.88rem;
}}

.vv-bench-table th {{
    text-align: left;
    padding: 0.65rem 0.75rem;
    border-bottom: 2px solid var(--vv-border);
    color: var(--vv-muted);
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}}

.vv-bench-table td {{
    padding: 0.65rem 0.75rem;
    border-bottom: 1px solid var(--vv-border);
    color: var(--vv-text);
}}

.vv-bench-prod {{
    background: var(--vv-accent-soft);
    font-weight: 600;
}}
</style>
""",
        unsafe_allow_html=True,
    )


def render_svg_gauge(risk_pct: float, dark_mode: bool) -> str:
    """Build a pure-SVG semi-circular Risk Speedometer Gauge (0-30 Safe, 30-60 Mod, 60-100 High)."""
    clamped = max(0.0, min(100.0, risk_pct))
    tier, tier_color, _ = classify_risk_tier(clamped)

    cx, cy, r = 160.0, 145.0, 108.0

    def pt(pct: float, radius: float = r) -> tuple[float, float]:
        # 0% = 180 deg (left), 100% = 0 deg (right)
        angle_rad = math.radians(180.0 - (pct / 100.0) * 180.0)
        return cx + radius * math.cos(angle_rad), cy - radius * math.sin(angle_rad)

    def arc(start_pct: float, end_pct: float) -> str:
        x1, y1 = pt(start_pct)
        x2, y2 = pt(end_pct)
        return f"M {x1:.2f} {y1:.2f} A {r:.2f} {r:.2f} 0 0 1 {x2:.2f} {y2:.2f}"

    nx, ny = pt(clamped, radius=88.0)
    text_color = "#F8FAFC" if dark_mode else "#1E293B"
    muted_color = "#94A3B8" if dark_mode else "#64748B"
    hub_color = "#F8FAFC" if dark_mode else "#1E293B"
    track_bg = "#334155" if dark_mode else "#E2E8F0"

    return f"""
<div style="display:flex;flex-direction:column;align-items:center;justify-content:center;padding:0.25rem 0;">
<svg viewBox="0 0 320 185" width="100%" style="max-width:340px;" aria-label="Cardiovascular Risk Gauge">
  <path d="{arc(0, 100)}" fill="none" stroke="{track_bg}" stroke-width="22" stroke-linecap="butt"/>
  <path d="{arc(0, 30)}" fill="none" stroke="#0F766E" stroke-width="18" stroke-linecap="butt"/>
  <path d="{arc(30.4, 60)}" fill="none" stroke="#D97706" stroke-width="18" stroke-linecap="butt"/>
  <path d="{arc(60.4, 100)}" fill="none" stroke="#B91C1C" stroke-width="18" stroke-linecap="butt"/>
  <text x="36" y="164" font-size="11" font-weight="600" fill="{muted_color}">0%</text>
  <text x="86" y="45" font-size="11" font-weight="600" fill="{muted_color}">30%</text>
  <text x="215" y="45" font-size="11" font-weight="600" fill="{muted_color}">60%</text>
  <text x="266" y="164" font-size="11" font-weight="600" fill="{muted_color}">100%</text>
  <line x1="{cx:.1f}" y1="{cy:.1f}" x2="{nx:.2f}" y2="{ny:.2f}" stroke="{hub_color}" stroke-width="3.5" stroke-linecap="round"/>
  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="7.5" fill="{hub_color}"/>
  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.5" fill="{tier_color}"/>
  <text x="{cx:.1f}" y="124" text-anchor="middle" font-size="28" font-weight="800" fill="{text_color}">{clamped:.1f}%</text>
  <text x="{cx:.1f}" y="176" text-anchor="middle" font-size="12" font-weight="700" fill="{tier_color}">{tier.upper()}</text>
</svg>
</div>
"""


def render_svg_ecg(heart_rate: int, risk_pct: float, dark_mode: bool) -> str:
    """Build an animated SVG ECG trace synced visually to heart rate and risk tier."""
    _, stroke_color, _ = classify_risk_tier(risk_pct)
    grid_color = "rgba(148, 163, 184, 0.14)" if dark_mode else "rgba(15, 118, 110, 0.08)"
    dur_sec = max(1.1, min(3.2, 140.0 / max(55, int(heart_rate))))
    return f"""
<div style="--ecg-dur:{dur_sec:.2f}s;padding:0.2rem 0;">
<svg viewBox="0 0 420 74" width="100%" height="64" aria-label="Simulated ECG Waveform">
  <defs>
    <pattern id="ecg-grid" width="20" height="20" patternUnits="userSpaceOnUse">
      <path d="M 20 0 L 0 0 0 20" fill="none" stroke="{grid_color}" stroke-width="1"/>
    </pattern>
  </defs>
  <rect width="420" height="74" rx="8" fill="url(#ecg-grid)"/>
  <path class="vv-ecg-path"
        d="M 0 40 L 48 40 L 56 34 L 64 40 L 76 40 L 82 46 L 90 10 L 98 62 L 105 40 L 122 40 L 134 31 L 148 40
           L 196 40 L 204 34 L 212 40 L 224 40 L 230 46 L 238 10 L 246 62 L 253 40 L 270 40 L 282 31 L 296 40
           L 344 40 L 352 34 L 360 40 L 372 40 L 378 46 L 386 10 L 394 62 L 401 40 L 420 40"
        fill="none" stroke="{stroke_color}" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round"/>
</svg>
</div>
"""


def render_card_header(title: str, svg_path: str) -> None:
    """Render a consistent bordered-card section header with an inline SVG icon."""
    st.markdown(
        f"""
<div class="vv-card-header">
  <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="#0F766E" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
    {svg_path}
  </svg>
  <span>{html.escape(title)}</span>
</div>
""",
        unsafe_allow_html=True,
    )


def render_shap_panel(
    escalators: list[dict[str, Any]],
    shields: list[dict[str, Any]],
) -> None:
    """Render Risk Escalators and Protective Shields with normalized horizontal bars."""
    max_abs = max(
        [item["abs_shap"] for item in escalators + shields] or [0.1]
    )
    col_esc, col_shd = st.columns(2, gap="medium")

    with col_esc:
        st.markdown("**Risk Escalators** (Increasing Risk)")
        if not escalators:
            st.caption("No notable risk-increasing contributors above threshold.")
        else:
            for item in escalators:
                width_pct = min(100.0, max(8.0, (item["abs_shap"] / max_abs) * 100.0))
                st.markdown(
                    f"""
<div class="vv-shap-row">
  <div class="vv-shap-meta">
    <span><strong>{html.escape(item['label'])}</strong>: {html.escape(item['value_str'])}</span>
    <span style="color:#B91C1C;font-weight:700;">+{item['shap']:.3f}</span>
  </div>
  <div class="vv-shap-track">
    <div class="vv-shap-fill-pos" style="width:{width_pct:.1f}%;"></div>
  </div>
</div>
""",
                    unsafe_allow_html=True,
                )

    with col_shd:
        st.markdown("**Protective Shields** (Lowering Risk)")
        if not shields:
            st.caption("No notable protective contributors below threshold.")
        else:
            for item in shields:
                width_pct = min(100.0, max(8.0, (item["abs_shap"] / max_abs) * 100.0))
                st.markdown(
                    f"""
<div class="vv-shap-row">
  <div class="vv-shap-meta">
    <span><strong>{html.escape(item['label'])}</strong>: {html.escape(item['value_str'])}</span>
    <span style="color:#0F766E;font-weight:700;">{item['shap']:.3f}</span>
  </div>
  <div class="vv-shap-track">
    <div class="vv-shap-fill-neg" style="width:{width_pct:.1f}%;"></div>
  </div>
</div>
""",
                    unsafe_allow_html=True,
                )


def build_patient_memo(
    patient: dict[str, Any],
    derived: dict[str, float | int],
    risk_pct: float,
    heart_age: float,
    escalators: list[dict[str, Any]],
    shields: list[dict[str, Any]],
    sim_summary: dict[str, Any] | None,
    metrics: dict[str, Any],
) -> str:
    """Create a structured clinical summary memo in Markdown format."""
    tier, _, guidance = classify_risk_tier(risk_pct)
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    prod_metrics = metrics["model_b"]["metrics"]

    lines = [
        "# VascuVision Clinical Cardiovascular Risk Summary",
        f"Generated: {generated_at}",
        f"Model: Production XGBoost (Model B, 23 features | ROC-AUC {prod_metrics['roc_auc']:.4f})",
        "",
        "## 1. Patient Profile & Vitals",
        f"- Age: {int(patient['age_years'])} years | Sex: {'Male' if int(patient['gender']) == 1 else 'Female'}",
        f"- Height: {int(patient['height'])} cm | Weight: {float(patient['weight']):.1f} kg | BMI: {derived['bmi']:.2f} kg/m^2",
        f"- Blood Pressure: {int(patient['systolic_bp'])}/{int(patient['diastolic_bp'])} mmHg",
        f"- Pulse Pressure: {derived['pulse_pressure']} mmHg | Mean Arterial Pressure (MAP): {derived['map']:.2f} mmHg",
        f"- Resting Heart Rate: {int(patient['heart_rate'])} BPM",
        f"- Cholesterol: {LAB_LEVEL_LABELS[int(patient['cholesterol'])]} | Glucose: {LAB_LEVEL_LABELS[int(patient['glucose'])]}",
        f"- Lifestyle: Smoker={'Yes' if patient['smoke'] else 'No'}, Alcohol={'Yes' if patient['alco'] else 'No'}, Physically Active={'Yes' if patient['active'] else 'No'}",
        f"- Chest Pain: {CHEST_PAIN_LABELS[int(patient['chest_pain'])]}",
        f"- Symptoms/History: SOB={'Yes' if patient['shortness_of_breath'] else 'No'}, Fatigue={'Yes' if patient['chronic_fatigue'] else 'No'}, Dizziness={'Yes' if patient['dizziness'] else 'No'}, Family History={'Yes' if patient['family_history'] else 'No'}",
        "",
        "## 2. Risk Assessment",
        f"- Predicted CVD Risk: {risk_pct:.2f}% ({tier})",
        f"- Estimated Vascular Heart Age: {heart_age:.1f} years (Delta vs. Chronological Age: {heart_age - float(patient['age_years']):+.1f} years)",
        f"- Clinical Interpretation: {guidance}",
        "",
        "## 3. Local SHAP Attribution",
        "### Risk Escalators",
    ]

    if escalators:
        for item in escalators:
            lines.append(f"- {item['label']} ({item['value_str']}): {item['shap']:+.4f} log-odds")
    else:
        lines.append("- None above attribution threshold.")

    lines.append("")
    lines.append("### Protective Shields")
    if shields:
        for item in shields:
            lines.append(f"- {item['label']} ({item['value_str']}): {item['shap']:+.4f} log-odds")
    else:
        lines.append("- None below attribution threshold.")

    if sim_summary is not None:
        lines.extend(
            [
                "",
                "## 4. What-If Lifestyle Simulation",
                f"- Baseline Risk: {sim_summary['baseline_risk']:.2f}% -> Simulated Risk: {sim_summary['sim_risk']:.2f}% (Change: {sim_summary['risk_delta']:+.2f} percentage points)",
                f"- Baseline Vascular Heart Age: {sim_summary['baseline_heart_age']:.1f} yrs -> Simulated: {sim_summary['sim_heart_age']:.1f} yrs (Improvement: {sim_summary['heart_age_improvement']:+.1f} yrs)",
                f"- Simulated BP: {sim_summary['sim_sbp']}/{sim_summary['sim_dbp']} mmHg | Simulated Weight: {sim_summary['sim_weight']:.1f} kg (BMI {sim_summary['sim_bmi']:.2f})",
            ]
        )

    lines.extend(
        [
            "",
            "---",
            "Clinical Decision Support Notice: VascuVision provides statistical risk estimation for screening and preventive planning and does not replace physician diagnosis.",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    """Render the VascuVision 3-tab clinical dashboard."""
    metrics = load_metrics()
    model, scaler, explainer = load_model_artifacts()

    # Top Navigation Bar with Dark Mode Toggle
    nav_left, nav_right = st.columns([5.2, 1.0], vertical_alignment="center")
    with nav_right:
        dark_mode = st.toggle("Dark Mode", value=False, key="vv_dark_mode")

    inject_theme_css(dark_mode)

    prod_m = metrics["model_b"]["metrics"]
    total_rows = metrics["split"]["total_rows"]

    with nav_left:
        st.markdown(
            f"""
<div class="vv-topbar">
  <div class="vv-brand">
    <svg width="32" height="32" viewBox="0 0 32 32" fill="none" aria-hidden="true">
      <rect width="32" height="32" rx="8" fill="#0F766E"/>
      <path d="M5 17H10.5L13.5 10L17 23L20.5 14L22.5 17H27" stroke="#FFFFFF" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>
    </svg>
    <div>
      <div class="vv-brand-title">VascuVision Clinical Suite</div>
      <div class="vv-brand-sub">Cardiovascular Risk Stratification &amp; Preventive Simulation</div>
    </div>
  </div>
  <div style="display:flex;gap:0.5rem;align-items:center;flex-wrap:wrap;">
    <span class="vv-pill">Model B · XGBoost</span>
    <span class="vv-pill">ROC-AUC {prod_m['roc_auc']:.4f}</span>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )

    # Hero Header Section
    st.markdown(
        f"""
<div class="vv-hero">
  <div class="vv-hero-title">Precision Vascular Risk Assessment</div>
  <p class="vv-hero-desc">
    Real-time cardiometabolic scoring combining physiological vitals, derived hemodynamic indices, and symptom-level clinical telemetry with patient-specific SHAP explainability.
  </p>
  <div class="vv-kpi-strip">
    <div class="vv-kpi-box">
      <div class="vv-kpi-label">Validation Cohort</div>
      <div class="vv-kpi-val">{total_rows:,} Records</div>
    </div>
    <div class="vv-kpi-box">
      <div class="vv-kpi-label">Production ROC-AUC</div>
      <div class="vv-kpi-val">{prod_m['roc_auc']:.4f}</div>
    </div>
    <div class="vv-kpi-box">
      <div class="vv-kpi-label">Sensitivity (Recall)</div>
      <div class="vv-kpi-val">{prod_m['recall'] * 100:.1f}%</div>
    </div>
    <div class="vv-kpi-box">
      <div class="vv-kpi-label">Feature Parity</div>
      <div class="vv-kpi-val">{len(metrics['feature_names'])} Clinical Signals</div>
    </div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "Heart Check & Results",
            "Lifestyle Simulator (What-If)",
            "Clinical Benchmarks & Export",
        ]
    )

    # Ensure valid initial session state for BP coupling
    if "vv_sbp" not in st.session_state:
        st.session_state["vv_sbp"] = 128
    if "vv_dbp" not in st.session_state:
        st.session_state["vv_dbp"] = 82

    # ------------------------------------------------------------------
    # TAB 1: Heart Check & Results
    # ------------------------------------------------------------------
    with tab1:
        col_inputs, col_results = st.columns([1.02, 1.18], gap="large")

        with col_inputs:
            # Card 1: Demographics
            with st.container(border=True):
                render_card_header(
                    "Demographics & Anthropometrics",
                    '<circle cx="12" cy="7" r="4"/><path d="M5.5 21a6.5 6.5 0 0 1 13 0"/>',
                )
                d_col1, d_col2 = st.columns(2)
                with d_col1:
                    age_years = st.slider("Age (years)", min_value=18, max_value=90, value=54, key="vv_age")
                    height = st.slider("Height (cm)", min_value=140, max_value=210, value=170, key="vv_height")
                with d_col2:
                    gender_label = st.selectbox("Biological Sex", options=["Female", "Male"], index=1, key="vv_gender")
                    weight = st.slider("Weight (kg)", min_value=40.0, max_value=200.0, value=78.0, step=0.5, key="vv_weight")
                gender_val = 1 if gender_label == "Male" else 0
                live_bmi = round(weight / ((height / 100.0) ** 2), 2)
                st.markdown(
                    f'<div class="vv-derived-row"><span class="vv-derived-chip">Computed BMI: <strong>{live_bmi:.2f}</strong> kg/m^2</span></div>',
                    unsafe_allow_html=True,
                )

            # Card 2: Vitals
            with st.container(border=True):
                render_card_header(
                    "Vitals & Hemodynamics",
                    '<path d="M3 12h4l3-7 4 14 3-7h4"/>',
                )
                v_col1, v_col2 = st.columns(2)
                with v_col1:
                    systolic_bp = st.slider(
                        "Systolic BP (mmHg)",
                        min_value=80,
                        max_value=240,
                        key="vv_sbp",
                    )
                max_dbp = min(150, systolic_bp - 1)
                if st.session_state["vv_dbp"] > max_dbp:
                    st.session_state["vv_dbp"] = max(40, max_dbp)
                with v_col2:
                    diastolic_bp = st.slider(
                        "Diastolic BP (mmHg)",
                        min_value=40,
                        max_value=max(41, max_dbp),
                        key="vv_dbp",
                        help="Constrained strictly below Systolic BP.",
                    )
                heart_rate = st.slider(
                    "Resting Heart Rate (BPM)",
                    min_value=55,
                    max_value=120,
                    value=74,
                    key="vv_hr",
                )
                live_pp = systolic_bp - diastolic_bp
                live_map = round(diastolic_bp + (live_pp / 3.0), 2)
                st.markdown(
                    f"""
<div class="vv-derived-row">
  <span class="vv-derived-chip">Pulse Pressure: <strong>{live_pp}</strong> mmHg</span>
  <span class="vv-derived-chip">Mean Arterial Pressure (MAP): <strong>{live_map:.2f}</strong> mmHg</span>
</div>
""",
                    unsafe_allow_html=True,
                )

            # Card 3: Labs
            with st.container(border=True):
                render_card_header(
                    "Laboratory Biomarkers",
                    '<path d="M9 3h6"/><path d="M10 3v5l-5 9a2 2 0 0 0 1.7 3h10.6A2 2 0 0 0 19 17l-5-9V3"/>',
                )
                l_col1, l_col2 = st.columns(2)
                with l_col1:
                    cholesterol = st.selectbox(
                        "Cholesterol",
                        options=[1, 2, 3],
                        format_func=lambda x: f"{x} - {LAB_LEVEL_LABELS[x]}",
                        index=0,
                        key="vv_chol",
                    )
                with l_col2:
                    glucose = st.selectbox(
                        "Glucose",
                        options=[1, 2, 3],
                        format_func=lambda x: f"{x} - {LAB_LEVEL_LABELS[x]}",
                        index=0,
                        key="vv_gluc",
                    )

            # Card 4: Lifestyle
            with st.container(border=True):
                render_card_header(
                    "Lifestyle Factors",
                    '<path d="M12 21s-7-4.5-9-9.5C1.5 7.5 4.5 4 8 4c2 0 3.3 1 4 2.2C12.7 5 14 4 16 4c3.5 0 6.5 3.5 5 7.5-2 5-9 9.5-9 9.5z"/>',
                )
                ls_col1, ls_col2, ls_col3 = st.columns(3)
                with ls_col1:
                    smoke = st.checkbox("Current Smoker", value=False, key="vv_smoke")
                with ls_col2:
                    alco = st.checkbox("Alcohol Intake", value=False, key="vv_alco")
                with ls_col3:
                    active = st.checkbox("Physically Active", value=True, key="vv_active")

            # Card 5: Clinical Symptoms & History
            with st.container(border=True):
                render_card_header(
                    "Clinical Symptoms & Family History",
                    '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M8 10h8"/><path d="M8 14h5"/>',
                )
                chest_pain = st.selectbox(
                    "Chest Pain Classification",
                    options=[0, 1, 2, 3],
                    format_func=lambda x: f"{x} - {CHEST_PAIN_LABELS[x]}",
                    index=0,
                    key="vv_cp",
                )
                sym_col1, sym_col2 = st.columns(2)
                with sym_col1:
                    shortness_of_breath = st.checkbox("Shortness of Breath", value=False, key="vv_sob")
                    dizziness = st.checkbox("Dizziness", value=False, key="vv_dizz")
                with sym_col2:
                    chronic_fatigue = st.checkbox("Chronic Fatigue", value=False, key="vv_fatigue")
                    family_history = st.checkbox("Family History of CVD", value=False, key="vv_fh")

        patient_data: dict[str, Any] = {
            "age_years": age_years,
            "gender": gender_val,
            "height": height,
            "weight": weight,
            "systolic_bp": systolic_bp,
            "diastolic_bp": diastolic_bp,
            "cholesterol": cholesterol,
            "glucose": glucose,
            "smoke": int(smoke),
            "alco": int(alco),
            "active": int(active),
            "heart_rate": heart_rate,
            "shortness_of_breath": int(shortness_of_breath),
            "chronic_fatigue": int(chronic_fatigue),
            "dizziness": int(dizziness),
            "family_history": int(family_history),
            "chest_pain": chest_pain,
        }

        risk_pct, heart_age, _, df_scaled, derived = predict_risk(
            patient_data, model, scaler, metrics
        )
        tier, tier_color, guidance = classify_risk_tier(risk_pct)
        escalators, shields = explain_patient_shap(
            patient_data, df_scaled, explainer, metrics["feature_names"]
        )

        with col_results:
            # Gauge + Alert Card
            with st.container(border=True):
                render_card_header(
                    "Cardiovascular Risk Score",
                    '<path d="M12 13l4-4"/><path d="M5.5 18a9 9 0 1 1 13 0"/>',
                )
                st.markdown(render_svg_gauge(risk_pct, dark_mode), unsafe_allow_html=True)
                if risk_pct >= 60.0:
                    st.markdown(
                        f'<div class="vv-alert-high"><strong>High-Risk Clinical Alert ({risk_pct:.1f}%):</strong> {html.escape(guidance)}</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f'<div class="vv-alert-ok"><strong>{html.escape(tier)} ({risk_pct:.1f}%):</strong> {html.escape(guidance)}</div>',
                        unsafe_allow_html=True,
                    )

            # Vascular Heart Age & ECG Card
            with st.container(border=True):
                render_card_header(
                    "Vascular Heart Age & Telemetry",
                    '<path d="M2 12h4l2-5 4 10 2-5h8"/>',
                )
                ha_col1, ha_col2, ha_col3 = st.columns(3)
                ha_delta = round(heart_age - float(age_years), 1)
                ha_delta_str = f"{ha_delta:+.1f} yrs"
                ha_col1.metric("Chronological Age", f"{age_years} yrs")
                ha_col2.metric("Vascular Heart Age", f"{heart_age:.1f} yrs", delta=ha_delta_str, delta_color="inverse")
                ha_col3.metric("Resting Pulse", f"{heart_rate} BPM", delta=f"MAP {derived['map']:.1f}")
                st.markdown(render_svg_ecg(heart_rate, risk_pct, dark_mode), unsafe_allow_html=True)

            # Local SHAP Explanation Card
            with st.container(border=True):
                render_card_header(
                    "Explainable AI Attribution (Local SHAP)",
                    '<path d="M4 20h16"/><path d="M7 16V8"/><path d="M12 16V4"/><path d="M17 16v-6"/>',
                )
                render_shap_panel(escalators, shields)

    # ------------------------------------------------------------------
    # TAB 2: Lifestyle Simulator ("What-If")
    # ------------------------------------------------------------------
    with tab2:
        sim_left, sim_right = st.columns([0.95, 1.25], gap="large")

        with sim_left:
            with st.container(border=True):
                render_card_header(
                    "Interactive Intervention Controls",
                    '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
                )
                max_sbp_drop = max(0, int(systolic_bp) - 80)
                sbp_reduction = st.slider(
                    "Systolic BP Reduction (mmHg)",
                    min_value=0,
                    max_value=max(1, min(40, max_sbp_drop)) if max_sbp_drop > 0 else 0,
                    value=min(15, max_sbp_drop),
                    disabled=(max_sbp_drop == 0),
                    help="Proportionally adjusts Diastolic BP by 0.55x of the Systolic BP reduction.",
                    key="sim_sbp_drop",
                )

                max_wt_loss = max(0.0, float(weight) - 40.0)
                weight_loss = st.slider(
                    "Weight Loss (kg)",
                    min_value=0.0,
                    max_value=round(min(30.0, max_wt_loss), 1) if max_wt_loss >= 0.5 else 0.0,
                    value=round(min(5.0, max_wt_loss), 1),
                    step=0.5,
                    disabled=(max_wt_loss < 0.5),
                    help="Recalculates BMI dynamically using baseline height.",
                    key="sim_wt_loss",
                )

                if smoke:
                    sim_quit_smoke = st.checkbox(
                        "Smoking Cessation (Quit Smoking)",
                        value=True,
                        key="sim_quit_smoke",
                    )
                    sim_smoke_val = 0 if sim_quit_smoke else 1
                else:
                    sim_smoke_val = 0
                    st.caption("Smoking Cessation: Patient is already a non-smoker at baseline.")

                sim_active_bool = st.toggle(
                    "Engage in Regular Physical Activity",
                    value=True,
                    key="sim_active",
                )

        sim_sbp = max(80, int(round(systolic_bp - sbp_reduction)))
        dbp_drop = 0.55 * sbp_reduction
        sim_dbp = max(40, min(sim_sbp - 1, int(round(diastolic_bp - dbp_drop))))
        sim_weight = max(40.0, round(float(weight) - float(weight_loss), 1))

        sim_patient = dict(patient_data)
        sim_patient["systolic_bp"] = sim_sbp
        sim_patient["diastolic_bp"] = sim_dbp
        sim_patient["weight"] = sim_weight
        sim_patient["smoke"] = sim_smoke_val
        sim_patient["active"] = int(sim_active_bool)

        sim_risk_pct, sim_heart_age, _, _, sim_derived = predict_risk(
            sim_patient, model, scaler, metrics
        )
        risk_delta = round(sim_risk_pct - risk_pct, 2)
        ha_improvement = round(heart_age - sim_heart_age, 1)

        sim_summary = {
            "baseline_risk": risk_pct,
            "sim_risk": sim_risk_pct,
            "risk_delta": risk_delta,
            "baseline_heart_age": heart_age,
            "sim_heart_age": sim_heart_age,
            "heart_age_improvement": ha_improvement,
            "sim_sbp": sim_sbp,
            "sim_dbp": sim_dbp,
            "sim_weight": sim_weight,
            "sim_bmi": sim_derived["bmi"],
        }

        with sim_right:
            with st.container(border=True):
                render_card_header(
                    "Baseline vs. Simulated Cardiovascular Outcome",
                    '<path d="M3 3v18h18"/><path d="M7 14l4-4 4 3 5-6"/>',
                )
                m1, m2, m3 = st.columns(3)
                m1.metric("Baseline Risk", f"{risk_pct:.1f}%")
                m2.metric(
                    "Simulated Risk",
                    f"{sim_risk_pct:.1f}%",
                    delta=f"{risk_delta:+.1f}%",
                    delta_color="inverse",
                )
                m3.metric(
                    "Heart Age Improvement",
                    f"{sim_heart_age:.1f} yrs",
                    delta=f"{-ha_improvement:+.1f} yrs",
                    delta_color="inverse",
                )

                g1, g2 = st.columns(2)
                with g1:
                    st.caption("Baseline Risk Trajectory")
                    st.markdown(render_svg_gauge(risk_pct, dark_mode), unsafe_allow_html=True)
                with g2:
                    st.caption("Post-Intervention Trajectory")
                    st.markdown(render_svg_gauge(sim_risk_pct, dark_mode), unsafe_allow_html=True)

                st.markdown(
                    f"""
<div class="vv-derived-row">
  <span class="vv-derived-chip">Simulated BP: <strong>{sim_sbp}/{sim_dbp}</strong> mmHg (Baseline {systolic_bp}/{diastolic_bp})</span>
  <span class="vv-derived-chip">Simulated BMI: <strong>{sim_derived['bmi']:.2f}</strong> kg/m^2 (Baseline {derived['bmi']:.2f})</span>
  <span class="vv-derived-chip">Simulated MAP: <strong>{sim_derived['map']:.2f}</strong> mmHg</span>
</div>
""",
                    unsafe_allow_html=True,
                )

    # ------------------------------------------------------------------
    # TAB 3: Clinical Benchmarks & Export
    # ------------------------------------------------------------------
    with tab3:
        bench_col, export_col = st.columns([1.25, 0.95], gap="large")

        with bench_col:
            with st.container(border=True):
                render_card_header(
                    "Model A (14-Feature Baseline) vs. Model B (23-Feature Production)",
                    '<rect x="3" y="3" width="18" height="18" rx="2"/><path d="M3 9h18"/><path d="M9 21V9"/>',
                )
                model_a_models = metrics["model_a"]["models"]
                rows_spec = [
                    ("Model A (14f)", "Logistic Regression", model_a_models["logistic_regression"], False),
                    ("Model A (14f)", "Random Forest", model_a_models["random_forest"], False),
                    ("Model A (14f)", "XGBoost", model_a_models["xgboost"], False),
                    ("Model A (14f)", "Soft Voting Ensemble", model_a_models["soft_voting_ensemble"], False),
                    ("Model B (23f)", "Production XGBoost", metrics["model_b"]["metrics"], True),
                ]
                table_rows_html = []
                for cohort, name, m, is_prod in rows_spec:
                    cls = ' class="vv-bench-prod"' if is_prod else ""
                    table_rows_html.append(
                        f"<tr{cls}>"
                        f"<td>{html.escape(cohort)}</td>"
                        f"<td>{html.escape(name)}</td>"
                        f"<td>{m['accuracy']:.4f}</td>"
                        f"<td>{m['precision']:.4f}</td>"
                        f"<td>{m['recall']:.4f}</td>"
                        f"<td>{m['f1_score']:.4f}</td>"
                        f"<td>{m['roc_auc']:.4f}</td>"
                        f"<td>{m['false_negatives']:,}</td>"
                        f"</tr>"
                    )
                st.markdown(
                    f"""
<table class="vv-bench-table">
  <thead>
    <tr>
      <th>Cohort</th>
      <th>Model</th>
      <th>Accuracy</th>
      <th>Precision</th>
      <th>Recall</th>
      <th>F1</th>
      <th>ROC-AUC</th>
      <th>Missed CVD (FN)</th>
    </tr>
  </thead>
  <tbody>
    {''.join(table_rows_html)}
  </tbody>
</table>
""",
                    unsafe_allow_html=True,
                )

                ens_m = model_a_models["soft_voting_ensemble"]
                fn_drop = ens_m["false_negatives"] - prod_m["false_negatives"]
                auc_gain = prod_m["roc_auc"] - ens_m["roc_auc"]
                st.markdown(
                    f'<div class="vv-alert-ok"><strong>Clinical Benchmark Gain:</strong> Enriching with symptom &amp; history signals raised ROC-AUC by <strong>+{auc_gain:.4f}</strong> ({ens_m["roc_auc"]:.4f} to {prod_m["roc_auc"]:.4f}) and eliminated <strong>{fn_drop:,}</strong> missed CVD cases on the held-out 13,694-patient test cohort.</div>',
                    unsafe_allow_html=True,
                )

            with st.container(border=True):
                render_card_header(
                    "Global Production Feature Importances (Top 10)",
                    '<path d="M4 6h16"/><path d="M4 12h12"/><path d="M4 18h8"/>',
                )
                top_imps = list(metrics["feature_importances"].items())[:10]
                max_imp = top_imps[0][1] if top_imps else 1.0
                for feat, imp in top_imps:
                    w = (imp / max_imp) * 100.0 if max_imp else 0.0
                    st.markdown(
                        f"""
<div class="vv-shap-row">
  <div class="vv-shap-meta">
    <span><strong>{html.escape(feat)}</strong></span>
    <span>{imp:.4f}</span>
  </div>
  <div class="vv-shap-track">
    <div class="vv-shap-fill-neg" style="width:{w:.1f}%;"></div>
  </div>
</div>
""",
                        unsafe_allow_html=True,
                    )

        with export_col:
            with st.container(border=True):
                render_card_header(
                    "Patient Summary Memo & Export",
                    '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/><path d="M12 18v-6"/><path d="M9 15l3 3 3-3"/>',
                )
                memo_text = build_patient_memo(
                    patient=patient_data,
                    derived=derived,
                    risk_pct=risk_pct,
                    heart_age=heart_age,
                    escalators=escalators,
                    shields=shields,
                    sim_summary=sim_summary,
                    metrics=metrics,
                )
                st.text_area(
                    "Clinical Memo Preview",
                    value=memo_text,
                    height=390,
                    label_visibility="collapsed",
                )
                dl1, dl2 = st.columns(2)
                with dl1:
                    st.download_button(
                        label="Download Memo (.md)",
                        data=memo_text,
                        file_name="vascuvision_patient_memo.md",
                        mime="text/markdown",
                        use_container_width=True,
                    )
                with dl2:
                    st.download_button(
                        label="Download Memo (.txt)",
                        data=memo_text,
                        file_name="vascuvision_patient_memo.txt",
                        mime="text/plain",
                        use_container_width=True,
                    )


if __name__ == "__main__":
    main()
