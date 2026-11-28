"""VascuVision Clinical Cardiovascular Risk Assessment, Lifestyle Simulator & Assistant."""

from __future__ import annotations

from datetime import datetime
import html
import json
import math
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"
LOGO_PATH = ASSETS_DIR / "logo.svg"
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

DISCLAIMER_TEXT = (
    "Academic Prototype Disclaimer: VascuVision is an educational clinical decision-support "
    "prototype and does not constitute medical advice or replace evaluation by a licensed clinician."
)


st.set_page_config(
    page_title="VascuVision | Clinical CVD Risk Intelligence",
    page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else None,
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_data
def load_logo_svg() -> str:
    """Load the Heart-EKG SVG logo markup from assets/logo.svg."""
    if LOGO_PATH.exists():
        return LOGO_PATH.read_text(encoding="utf-8")
    return ""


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
            "#0D7A72",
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

    # Combine mutually exclusive chest_pain_0..3 OHE columns into one net Shapley contribution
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


def get_gemini_api_key() -> str | None:
    """Safely look up GEMINI_API_KEY in st.secrets or environment variables."""
    try:
        secret_val = st.secrets.get("GEMINI_API_KEY")
        if secret_val and str(secret_val).strip():
            return str(secret_val).strip()
    except Exception:
        pass

    env_val = os.environ.get("GEMINI_API_KEY", "").strip()
    return env_val or None


def build_patient_context_prompt(ctx: dict[str, Any]) -> str:
    """Serialize live patient session metrics for grounding the clinical assistant."""
    p = ctx["patient"]
    d = ctx["derived"]
    esc_lines = [
        f"- {item['label']} ({item['value_str']}): {item['shap']:+.3f} log-odds"
        for item in ctx["escalators"]
    ] or ["- None above threshold"]
    shd_lines = [
        f"- {item['label']} ({item['value_str']}): {item['shap']:+.3f} log-odds"
        for item in ctx["shields"]
    ] or ["- None below threshold"]

    sim = ctx["sim_summary"]
    return (
        f"Current Patient Profile & Live Inference:\n"
        f"- Chronological Age: {p['age_years']} yrs | Sex: {'Male' if p['gender'] == 1 else 'Female'}\n"
        f"- Height: {p['height']} cm | Weight: {p['weight']:.1f} kg | BMI: {d['bmi']:.2f} kg/m^2\n"
        f"- Blood Pressure: {p['systolic_bp']}/{p['diastolic_bp']} mmHg | Pulse Pressure: {d['pulse_pressure']} mmHg | MAP: {d['map']:.2f} mmHg\n"
        f"- Resting Heart Rate: {p['heart_rate']} BPM\n"
        f"- Cholesterol: {LAB_LEVEL_LABELS[p['cholesterol']]} | Glucose: {LAB_LEVEL_LABELS[p['glucose']]}\n"
        f"- Lifestyle: Smoker={'Yes' if p['smoke'] else 'No'}, Alcohol={'Yes' if p['alco'] else 'No'}, Active={'Yes' if p['active'] else 'No'}\n"
        f"- Symptoms: Chest Pain={CHEST_PAIN_LABELS[p['chest_pain']]}, SOB={'Yes' if p['shortness_of_breath'] else 'No'}, "
        f"Fatigue={'Yes' if p['chronic_fatigue'] else 'No'}, Dizziness={'Yes' if p['dizziness'] else 'No'}, Family History={'Yes' if p['family_history'] else 'No'}\n"
        f"- Predicted CVD Risk: {ctx['risk_pct']:.2f}% ({ctx['tier']})\n"
        f"- Vascular Heart Age: {ctx['heart_age']:.1f} yrs (Delta: {ctx['heart_age'] - p['age_years']:+.1f} yrs)\n"
        f"- Top SHAP Risk Escalators:\n" + "\n".join(esc_lines) + "\n"
        f"- Top SHAP Protective Shields:\n" + "\n".join(shd_lines) + "\n"
        f"- Active What-If Simulator Outcome: Simulated Risk {sim['sim_risk']:.2f}% "
        f"(Delta {sim['risk_delta']:+.2f}%), Simulated Heart Age {sim['sim_heart_age']:.1f} yrs "
        f"(BP {sim['sim_sbp']}/{sim['sim_dbp']} mmHg, BMI {sim['sim_bmi']:.2f})."
    )


def generate_local_clinical_response(query: str, ctx: dict[str, Any]) -> str:
    """Smart local clinical fallback engine grounded in live patient state & SHAP values."""
    q = query.lower().strip()
    p = ctx["patient"]
    d = ctx["derived"]
    risk_pct = ctx["risk_pct"]
    tier = ctx["tier"]
    heart_age = ctx["heart_age"]
    escalators = ctx["escalators"]
    shields = ctx["shields"]
    sim = ctx["sim_summary"]

    top_esc = (
        ", ".join(f"**{e['label']}** ({e['value_str']}, `{e['shap']:+.3f}`)" for e in escalators[:3])
        if escalators
        else "no strong risk escalators above threshold"
    )
    top_shd = (
        ", ".join(f"**{s['label']}** ({s['value_str']}, `{s['shap']:.3f}`)" for s in shields[:3])
        if shields
        else "no strong protective shields below threshold"
    )

    if any(k in q for k in ("shap", "driver", "why", "factor", "escalator", "shield", "explain")):
        reply = (
            f"For this patient's **{risk_pct:.1f}% ({tier})** score:\n\n"
            f"- **Top Risk Escalators (pushing risk up):** {top_esc}.\n"
            f"- **Top Protective Shields (lowering risk):** {top_shd}.\n\n"
            f"The Vascular Heart Age is **{heart_age:.1f} years** vs. chronological age **{p['age_years']} years**."
        )
    elif any(k in q for k in ("what-if", "what if", "simulat", "lower", "reduce", "improve", "recommend", "lifestyle", "bp", "pressure", "bmi", "weight", "smok", "active", "exercise")):
        bp_note = (
            f"Blood pressure is currently **{p['systolic_bp']}/{p['diastolic_bp']} mmHg** (MAP **{d['map']:.1f} mmHg**)"
            + (" — reducing SBP toward <120–130 mmHg is high-leverage." if p["systolic_bp"] >= 130 else " — within a controlled range.")
        )
        bmi_note = (
            f"BMI is **{d['bmi']:.2f} kg/m^2**."
            + (" Gradual weight reduction can lower hemodynamic load." if d["bmi"] >= 25.0 else " Weight is in a healthy band.")
        )
        sim_note = (
            f"Your current **What-If Simulator** settings ({sim['sim_sbp']}/{sim['sim_dbp']} mmHg, BMI {sim['sim_bmi']:.2f}) "
            f"shift predicted risk from **{risk_pct:.1f}%** to **{sim['sim_risk']:.1f}%** (**{sim['risk_delta']:+.2f} pp**) "
            f"and Vascular Heart Age to **{sim['sim_heart_age']:.1f} yrs**."
        )
        reply = f"{bp_note} {bmi_note}\n\n{sim_note}"
    elif any(k in q for k in ("symptom", "chest", "heart rate", "pulse", "dizzy", "dizz", "fatigue", "breath", "family")):
        sym_list = []
        if p["shortness_of_breath"]:
            sym_list.append("shortness of breath")
        if p["chronic_fatigue"]:
            sym_list.append("chronic fatigue")
        if p["dizziness"]:
            sym_list.append("dizziness")
        if p["family_history"]:
            sym_list.append("family CVD history")
        sym_str = ", ".join(sym_list) if sym_list else "none of the secondary warning symptoms"
        reply = (
            f"Reported **Chest Pain Profile**: **{CHEST_PAIN_LABELS[p['chest_pain']]}**; "
            f"resting heart rate is **{p['heart_rate']} BPM**; secondary flags present: **{sym_str}**.\n\n"
            f"Overall predicted risk is **{risk_pct:.1f}% ({tier})**, with top risk drivers: {top_esc}."
        )
    else:
        reply = (
            f"**Live Patient Snapshot:** Predicted CVD risk is **{risk_pct:.1f}% ({tier})** with an estimated "
            f"Vascular Heart Age of **{heart_age:.1f} years** (chronological **{p['age_years']} yrs**).\n\n"
            f"- **Vitals:** BP **{p['systolic_bp']}/{p['diastolic_bp']} mmHg** (MAP {d['map']:.1f}), HR **{p['heart_rate']} BPM**, BMI **{d['bmi']:.2f}**\n"
            f"- **Top Escalators:** {top_esc}\n"
            f"- **Top Shields:** {top_shd}\n"
            f"- **What-If Potential:** Current simulator target yields **{sim['sim_risk']:.1f}%** ({sim['risk_delta']:+.2f} pp)."
        )

    return f"{reply}\n\n*{DISCLAIMER_TEXT}*"


def ask_clinical_assistant(
    user_query: str,
    chat_history: list[dict[str, str]],
    ctx: dict[str, Any],
) -> tuple[str, str]:
    """Route query to Gemini 2.5 Flash if GEMINI_API_KEY exists; else fall back cleanly."""
    api_key = get_gemini_api_key()
    if api_key:
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=api_key)
            system_prompt = (
                "You are the VascuVision Clinical Decision-Support Assistant. "
                "Provide concise, medically accurate, empathetic explanations grounded strictly in the "
                "patient's live metrics and SHAP attributions below. Highlight actionable lifestyle and "
                "blood pressure insights without fabricating measurements. Always end with a brief note "
                "that VascuVision is an academic prototype and does not replace physician care.\n\n"
                + build_patient_context_prompt(ctx)
            )
            recent_turns = "\n".join(
                f"{msg['role'].capitalize()}: {msg['content']}" for msg in chat_history[-6:]
            )
            prompt = f"{recent_turns}\nUser: {user_query}" if recent_turns else user_query
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.3,
                    max_output_tokens=450,
                ),
            )
            text = (getattr(response, "text", None) or "").strip()
            if text:
                if "prototype" not in text.lower() and "replace" not in text.lower():
                    text = f"{text}\n\n*{DISCLAIMER_TEXT}*"
                return text, "Gemini 2.5 Flash"
        except Exception:
            pass

    return generate_local_clinical_response(user_query, ctx), "Local Clinical Engine"


def inject_theme_css(dark_mode: bool) -> None:
    """Apply the VascuVision Presentation Clinical Theme (#0D7A72, #0B3954, #F0F7F6, #FFFFFF)."""
    if dark_mode:
        bg_main = "#0B1622"
        bg_surface = "#112233"
        bg_subtle = "#152B3F"
        text_primary = "#F1F5F9"
        text_heading = "#F8FAFC"
        text_muted = "#94A3B8"
        border_color = "rgba(148, 163, 184, 0.22)"
        accent = "#14B8A6"
        accent_soft = "rgba(13, 122, 114, 0.22)"
        alert_bg = "rgba(185, 28, 28, 0.18)"
        alert_border = "rgba(248, 113, 113, 0.45)"
        alert_text = "#FCA5A5"
        input_bg = "#0F1D2C"
    else:
        bg_main = "#FFFFFF"
        bg_surface = "#FFFFFF"
        bg_subtle = "#F0F7F6"
        text_primary = "#0B3954"
        text_heading = "#0B3954"
        text_muted = "#475569"
        border_color = "#D7E6E4"
        accent = "#0D7A72"
        accent_soft = "#F0F7F6"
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
    --vv-navy: #0B3954;
    --vv-teal: #0D7A72;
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
    padding-top: 1.1rem !important;
    padding-bottom: 2.2rem !important;
    max-width: 1440px !important;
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
    padding: 0.85rem 1rem !important;
    box-shadow: 0 1px 3px rgba(11, 57, 84, 0.05) !important;
}}

/* Tabs with teal active underline */
[data-baseweb="tab-list"] {{
    gap: 1.35rem !important;
    border-bottom: 1px solid var(--vv-border) !important;
    padding-bottom: 0 !important;
}}

[data-baseweb="tab"] {{
    background-color: transparent !important;
    color: var(--vv-muted) !important;
    font-weight: 600 !important;
    font-size: 0.94rem !important;
    padding: 0.6rem 0.25rem !important;
}}

[data-baseweb="tab"][aria-selected="true"] {{
    color: var(--vv-accent) !important;
}}

[data-baseweb="tab-highlight"] {{
    background-color: #0D7A72 !important;
    height: 3px !important;
}}

/* Primary & Download buttons in Clinical Teal (#0D7A72) */
.stButton > button, .stDownloadButton > button {{
    background-color: #0D7A72 !important;
    color: #FFFFFF !important;
    border: 1px solid #0D7A72 !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    padding: 0.45rem 0.9rem !important;
    transition: background-color 0.15s ease;
}}

.stButton > button:hover, .stDownloadButton > button:hover {{
    background-color: #095C56 !important;
    border-color: #095C56 !important;
    color: #FFFFFF !important;
}}

.stButton > button[kind="secondary"] {{
    background-color: var(--vv-subtle) !important;
    color: var(--vv-heading) !important;
    border: 1px solid var(--vv-border) !important;
}}

.stButton > button[kind="secondary"]:hover {{
    border-color: #0D7A72 !important;
    color: var(--vv-accent) !important;
}}

/* Inputs in light/dark mode */
[data-baseweb="select"] > div, [data-baseweb="input"] > div {{
    background-color: {input_bg} !important;
    border-color: var(--vv-border) !important;
    color: var(--vv-text) !important;
}}

[data-testid="stSlider"] [role="slider"] {{
    background-color: #0D7A72 !important;
    border-color: #0D7A72 !important;
}}

/* Top nav & Hero */
.vv-topbar {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.7rem 1.1rem;
    background: var(--vv-surface);
    border: 1px solid var(--vv-border);
    border-radius: 12px;
    margin-bottom: 0.95rem;
}}

.vv-brand {{
    display: flex;
    align-items: center;
    gap: 0.75rem;
}}

.vv-brand-logo svg {{
    width: 38px;
    height: 38px;
    display: block;
}}

.vv-brand-title {{
    font-size: 1.2rem;
    font-weight: 800;
    color: var(--vv-heading);
    line-height: 1.15;
}}

.vv-brand-sub {{
    font-size: 0.78rem;
    color: var(--vv-muted);
}}

.vv-pill {{
    display: inline-block;
    padding: 0.24rem 0.65rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    background: var(--vv-accent-soft);
    color: var(--vv-accent);
    border: 1px solid var(--vv-border);
}}

.vv-hero {{
    background: var(--vv-subtle);
    border: 1px solid var(--vv-border);
    border-left: 4px solid #0D7A72;
    border-radius: 12px;
    padding: 1.05rem 1.25rem;
    margin-bottom: 1.1rem;
}}

.vv-hero-title {{
    font-size: 1.38rem;
    font-weight: 700;
    color: var(--vv-heading);
    margin: 0 0 0.3rem 0;
}}

.vv-hero-desc {{
    font-size: 0.9rem;
    color: var(--vv-muted);
    margin: 0;
    line-height: 1.48;
}}

.vv-kpi-strip {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.7rem;
    margin-top: 0.85rem;
}}

.vv-kpi-box {{
    background: var(--vv-surface);
    border: 1px solid var(--vv-border);
    border-radius: 10px;
    padding: 0.6rem 0.8rem;
}}

.vv-kpi-label {{
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--vv-muted);
    font-weight: 600;
}}

.vv-kpi-val {{
    font-size: 1.08rem;
    font-weight: 700;
    color: var(--vv-heading);
    margin-top: 0.12rem;
}}

.vv-card-header {{
    display: flex;
    align-items: center;
    gap: 0.5rem;
    font-size: 0.95rem;
    font-weight: 700;
    color: var(--vv-heading);
    padding-bottom: 0.42rem;
    margin-bottom: 0.6rem;
    border-bottom: 1px solid var(--vv-border);
}}

.vv-derived-row {{
    display: flex;
    gap: 0.55rem;
    flex-wrap: wrap;
    margin-top: 0.45rem;
}}

.vv-derived-chip {{
    background: var(--vv-subtle);
    border: 1px solid var(--vv-border);
    border-radius: 8px;
    padding: 0.32rem 0.62rem;
    font-size: 0.81rem;
    color: var(--vv-text);
}}

.vv-alert-high {{
    background: var(--vv-alert-bg);
    border: 1px solid var(--vv-alert-border);
    border-left: 4px solid #B91C1C;
    border-radius: 10px;
    padding: 0.72rem 0.9rem;
    color: var(--vv-alert-text);
    font-size: 0.86rem;
    margin-top: 0.6rem;
}}

.vv-alert-ok {{
    background: var(--vv-accent-soft);
    border: 1px solid var(--vv-border);
    border-left: 4px solid #0D7A72;
    border-radius: 10px;
    padding: 0.72rem 0.9rem;
    color: var(--vv-text);
    font-size: 0.86rem;
    margin-top: 0.6rem;
}}

.vv-shap-row {{
    margin-bottom: 0.58rem;
}}

.vv-shap-meta {{
    display: flex;
    justify-content: space-between;
    font-size: 0.82rem;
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
    background: #0D7A72;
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
    font-size: 0.86rem;
}}

.vv-bench-table th {{
    text-align: left;
    padding: 0.6rem 0.65rem;
    border-bottom: 2px solid var(--vv-border);
    color: var(--vv-muted);
    font-size: 0.76rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}}

.vv-bench-table td {{
    padding: 0.6rem 0.65rem;
    border-bottom: 1px solid var(--vv-border);
    color: var(--vv-text);
}}

.vv-bench-prod {{
    background: var(--vv-accent-soft);
    font-weight: 600;
}}

.vv-chat-head {{
    display: flex;
    align-items: center;
    gap: 0.6rem;
    padding-bottom: 0.5rem;
    margin-bottom: 0.55rem;
    border-bottom: 1px solid var(--vv-border);
}}

.vv-chat-head-logo svg {{
    width: 30px;
    height: 30px;
    display: block;
}}

.vv-chat-context {{
    background: var(--vv-subtle);
    border: 1px solid var(--vv-border);
    border-radius: 10px;
    padding: 0.55rem 0.75rem;
    font-size: 0.8rem;
    margin-bottom: 0.6rem;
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
        angle_rad = math.radians(180.0 - (pct / 100.0) * 180.0)
        return cx + radius * math.cos(angle_rad), cy - radius * math.sin(angle_rad)

    def arc(start_pct: float, end_pct: float) -> str:
        x1, y1 = pt(start_pct)
        x2, y2 = pt(end_pct)
        return f"M {x1:.2f} {y1:.2f} A {r:.2f} {r:.2f} 0 0 1 {x2:.2f} {y2:.2f}"

    nx, ny = pt(clamped, radius=88.0)
    text_color = "#F8FAFC" if dark_mode else "#0B3954"
    muted_color = "#94A3B8" if dark_mode else "#64748B"
    hub_color = "#F8FAFC" if dark_mode else "#0B3954"
    track_bg = "#243B53" if dark_mode else "#E2ECEA"

    return f"""
<div style="display:flex;flex-direction:column;align-items:center;justify-content:center;padding:0.2rem 0;">
<svg viewBox="0 0 320 185" width="100%" style="max-width:330px;" aria-label="Cardiovascular Risk Gauge">
  <path d="{arc(0, 100)}" fill="none" stroke="{track_bg}" stroke-width="22" stroke-linecap="butt"/>
  <path d="{arc(0, 30)}" fill="none" stroke="#0D7A72" stroke-width="18" stroke-linecap="butt"/>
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
    grid_color = "rgba(148, 163, 184, 0.14)" if dark_mode else "rgba(13, 122, 114, 0.09)"
    dur_sec = max(1.1, min(3.2, 140.0 / max(55, int(heart_rate))))
    return f"""
<div style="--ecg-dur:{dur_sec:.2f}s;padding:0.2rem 0;">
<svg viewBox="0 0 420 74" width="100%" height="62" aria-label="Simulated ECG Waveform">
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
  <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="#0D7A72" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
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
    max_abs = max([item["abs_shap"] for item in escalators + shields] or [0.1])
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
    <span style="color:#0D7A72;font-weight:700;">{item['shap']:.3f}</span>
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

    lines.extend(["", "---", DISCLAIMER_TEXT])
    return "\n".join(lines)


def render_chatbot_panel(
    ctx: dict[str, Any],
    logo_svg: str,
) -> None:
    """Render the right-side VascuVision Clinical Assistant panel grounded in live patient state."""
    avatar_arg: str | None = str(LOGO_PATH) if LOGO_PATH.exists() else None
    engine_label = "Gemini 2.5 Flash" if get_gemini_api_key() else "Local Clinical Engine"

    if "vv_chat_messages" not in st.session_state:
        st.session_state["vv_chat_messages"] = [
            {
                "role": "assistant",
                "content": (
                    f"Hello, I am the **VascuVision Assistant**. I am synced to this patient's live "
                    f"profile (**{ctx['risk_pct']:.1f}% {ctx['tier']}**, Vascular Heart Age **{ctx['heart_age']:.1f} yrs**). "
                    f"Ask about SHAP risk drivers, blood pressure/BMI impact, or What-If scenarios.\n\n"
                    f"*{DISCLAIMER_TEXT}*"
                ),
            }
        ]

    with st.container(border=True):
        head_col, clear_col = st.columns([3.2, 1.1], vertical_alignment="center")
        with head_col:
            st.markdown(
                f"""
<div class="vv-chat-head" style="border-bottom:none;margin-bottom:0;padding-bottom:0;">
  <div class="vv-chat-head-logo">{logo_svg}</div>
  <div>
    <div style="font-size:0.96rem;font-weight:700;line-height:1.15;">VascuVision Assistant</div>
    <div style="font-size:0.72rem;opacity:0.78;">{html.escape(engine_label)}</div>
  </div>
</div>
""",
                unsafe_allow_html=True,
            )
        with clear_col:
            if st.button("Reset", key="vv_chat_reset", type="secondary", use_container_width=True):
                st.session_state["vv_chat_messages"] = [
                    {
                        "role": "assistant",
                        "content": (
                            f"Session reset. Live context updated: **{ctx['risk_pct']:.1f}% ({ctx['tier']})**, "
                            f"Vascular Heart Age **{ctx['heart_age']:.1f} yrs**.\n\n*{DISCLAIMER_TEXT}*"
                        ),
                    }
                ]
                st.rerun()

        st.markdown(
            f"""
<div class="vv-chat-context">
  <strong>Live Context:</strong> {ctx['risk_pct']:.1f}% ({html.escape(ctx['tier'])}) ·
  Heart Age {ctx['heart_age']:.1f} yrs ·
  BP {ctx['patient']['systolic_bp']}/{ctx['patient']['diastolic_bp']}
</div>
""",
            unsafe_allow_html=True,
        )

        qp1, qp2 = st.columns(2)
        quick_prompt: str | None = None
        with qp1:
            if st.button("Top SHAP Drivers", key="vv_qp_shap", type="secondary", use_container_width=True):
                quick_prompt = "Explain this patient's top SHAP risk escalators and protective shields."
        with qp2:
            if st.button("How to Lower Risk", key="vv_qp_sim", type="secondary", use_container_width=True):
                quick_prompt = "How can blood pressure, weight, and lifestyle changes lower this patient's risk?"

        chat_box = st.container(height=430, border=False)
        with chat_box:
            for msg in st.session_state["vv_chat_messages"]:
                with st.chat_message(msg["role"], avatar=avatar_arg if msg["role"] == "assistant" else None):
                    st.markdown(msg["content"])

        typed_prompt = st.chat_input(
            "Ask about risk, SHAP, or lifestyle...",
            key="vv_chat_input",
        )
        active_prompt = typed_prompt or quick_prompt
        if active_prompt:
            st.session_state["vv_chat_messages"].append({"role": "user", "content": active_prompt})
            reply_text, _ = ask_clinical_assistant(
                active_prompt,
                st.session_state["vv_chat_messages"][:-1],
                ctx,
            )
            st.session_state["vv_chat_messages"].append({"role": "assistant", "content": reply_text})
            st.rerun()


def main() -> None:
    """Render the VascuVision 3-tab clinical dashboard and collapsible assistant panel."""
    metrics = load_metrics()
    model, scaler, explainer = load_model_artifacts()
    logo_svg = load_logo_svg()

    if "vv_chat_open" not in st.session_state:
        st.session_state["vv_chat_open"] = True
    if "vv_sbp" not in st.session_state:
        st.session_state["vv_sbp"] = 128
    if "vv_dbp" not in st.session_state:
        st.session_state["vv_dbp"] = 82

    # Top Navigation Bar with Logo, Assistant Toggle, and Dark Mode Toggle
    nav_left, nav_mid, nav_right = st.columns([4.4, 1.35, 0.95], vertical_alignment="center")
    with nav_mid:
        chat_btn_label = "Hide Assistant" if st.session_state["vv_chat_open"] else "Show Assistant"
        if st.button(chat_btn_label, key="vv_toggle_chat", type="secondary", use_container_width=True):
            st.session_state["vv_chat_open"] = not st.session_state["vv_chat_open"]
            st.rerun()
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
    <div class="vv-brand-logo">{logo_svg}</div>
    <div>
      <div class="vv-brand-title">VascuVision</div>
      <div class="vv-brand-sub">Clinical Cardiovascular Risk Intelligence &amp; Preventive Simulation</div>
    </div>
  </div>
  <div style="display:flex;gap:0.45rem;align-items:center;flex-wrap:wrap;">
    <span class="vv-pill">Model B · XGBoost</span>
    <span class="vv-pill">ROC-AUC {prod_m['roc_auc']:.4f}</span>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )

    # 72% Main Dashboard / 28% Right-Side VascuVision Assistant Panel
    if st.session_state["vv_chat_open"]:
        main_col, chat_col = st.columns([0.72, 0.28], gap="large")
    else:
        main_col = st.container()
        chat_col = None

    with main_col:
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

        # ------------------------------------------------------------------
        # TAB 1: Heart Check & Results (Screening Inputs + Dashboard + SHAP)
        # ------------------------------------------------------------------
        with tab1:
            col_inputs, col_results = st.columns([1.02, 1.18], gap="large")

            with col_inputs:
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
            tier, _, guidance = classify_risk_tier(risk_pct)
            escalators, shields = explain_patient_shap(
                patient_data, df_scaled, explainer, metrics["feature_names"]
            )

            with col_results:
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

                with st.container(border=True):
                    render_card_header(
                        "Vascular Heart Age & Telemetry",
                        '<path d="M2 12h4l2-5 4 10 2-5h8"/>',
                    )
                    ha_col1, ha_col2, ha_col3 = st.columns(3)
                    ha_delta = round(heart_age - float(age_years), 1)
                    ha_col1.metric("Chronological Age", f"{age_years} yrs")
                    ha_col2.metric(
                        "Vascular Heart Age",
                        f"{heart_age:.1f} yrs",
                        delta=f"{ha_delta:+.1f} yrs",
                        delta_color="inverse",
                    )
                    ha_col3.metric("Resting Pulse", f"{heart_rate} BPM", delta=f"MAP {derived['map']:.1f}")
                    st.markdown(render_svg_ecg(heart_rate, risk_pct, dark_mode), unsafe_allow_html=True)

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
                        height=380,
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

    # ------------------------------------------------------------------
    # Right-Side Clinical Chatbot Panel (~28% width, collapsible)
    # ------------------------------------------------------------------
    if chat_col is not None:
        live_context = {
            "patient": patient_data,
            "derived": derived,
            "risk_pct": risk_pct,
            "tier": tier,
            "heart_age": heart_age,
            "escalators": escalators,
            "shields": shields,
            "sim_summary": sim_summary,
        }
        with chat_col:
            render_chatbot_panel(live_context, logo_svg)


if __name__ == "__main__":
    main()
