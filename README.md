# VascuVision - AI-Driven Cardiovascular Risk Engine

VascuVision is a modular, explainable cardiovascular disease (CVD) risk screening and prescriptive lifestyle simulation web application built with Python, XGBoost, SHAP, and Streamlit.

## Key Features
- Modular Data Architecture: Implements the Adapter Pattern (BaseDatasetAdapter in src/schema.py) to validate and map external clinical datasets into a strict 14-column canonical medical schema.
- Physiological Data Cleaning: Filters impossible clinical outliers across 70,000 Kaggle records down to 68,470 validated records.
- Enriched 23-Feature Model: Combines baseline biometrics, engineered clinical features (bmi, pulse_pressure, map), and clinical symptom/history indicators using leak-free selective scaling.
- Explainable AI (SHAP): Translates local TreeExplainer values into plain-English Risk Escalators and Protective Shields.
- Interactive What-If Simulator: Real-time risk delta and Vascular Heart Age recalculation for BP reduction, weight loss, smoking cessation, and physical activity.

## Run Locally
1. pip install -r requirements.txt
2. streamlit run app.py
