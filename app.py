"""
=====================================================================
  MediGuard — AI-Powered Healthcare Claims Fraud Detection Platform
=====================================================================
Single-file Streamlit application.

Run with:
    streamlit run app.py

Folder layout expected next to this file:
    data/claims.csv
    data/patients.csv
    data/providers.csv
    models/best_model.pkl
=====================================================================
"""

import os
import io
import datetime as dt

import numpy as np
import pandas as pd
import joblib
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from fpdf import FPDF
from sklearn.metrics import roc_auc_score, precision_score, recall_score, fbeta_score

# =====================================================================
# 0. APP CONFIG
# =====================================================================
st.set_page_config(
    page_title="MediGuard | AI Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

# Your folder has best_model.pkl sitting directly next to app.py (no "models" subfolder).
# We check that location first, then fall back to a "models/" subfolder if you ever
# reorganize things later, so this keeps working either way.
_MODEL_CANDIDATES = [
    os.path.join(BASE_DIR, "best_model.pkl"),
    os.path.join(BASE_DIR, "models", "best_model.pkl"),
]
MODEL_PATH = next((p for p in _MODEL_CANDIDATES if os.path.exists(p)), _MODEL_CANDIDATES[0])

DEFAULT_THRESHOLD = 0.30  # tuned on precision/recall sweep — ~96% precision / ~75% recall

PRIMARY = "#5B5FEF"
PRIMARY_DARK = "#3730A3"
ACCENT = "#14B8A6"
DANGER = "#EF4444"
WARNING = "#F59E0B"
SUCCESS = "#10B981"

MODEL_FEATURES_NUMERIC = [
    "days_service_to_submission", "units_billed", "billed_amount",
    "allowed_amount", "paid_amount", "prior_provider_patient_visits", "age",
    "chronic_condition_count", "years_active", "avg_monthly_claim_volume",
    "prior_audit_flags", "service_year", "service_month", "service_day",
    "service_weekday", "submission_year", "submission_month",
    "submission_day", "enrollment_year", "enrollment_month",
    "billing_gap", "allowed_gap", "payment_ratio", "allowed_ratio",
    "high_value_claim", "high_volume_provider", "repeat_patient",
    "high_risk_specialty", "fast_submission", "claim_markup",
    "provider_risk_score", "claims_per_year", "billing_per_unit",
    "payment_per_unit", "high_risk_provider", "large_claim_flag",
]
MODEL_FEATURES_CATEGORICAL = [
    "procedure_code", "diagnosis_code", "place_of_service", "modifier_code",
    "gender", "state_patient", "plan_type", "specialty", "provider_type",
    "state_provider", "network_status", "provider_experience",
]
MODEL_FEATURES = MODEL_FEATURES_NUMERIC + MODEL_FEATURES_CATEGORICAL


# =====================================================================
# 1. STYLING
# =====================================================================
def inject_global_css():
    st.markdown(
        f"""
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&family=Inter:wght@400;500;600&display=swap');

            html, body, [class*="css"] {{ font-family: 'Inter', sans-serif; }}
            h1, h2, h3, h4 {{ font-family: 'Poppins', sans-serif !important; font-weight: 700 !important; }}

            #MainMenu {{visibility: hidden;}}
            footer {{visibility: hidden;}}

            .block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1250px; }}

            .mg-hero {{
                background: linear-gradient(120deg, {PRIMARY} 0%, {PRIMARY_DARK} 55%, {ACCENT} 130%);
                border-radius: 22px; padding: 2.6rem 2.8rem; color: white; margin-bottom: 1.8rem;
                box-shadow: 0 14px 34px rgba(91, 95, 239, 0.28); position: relative; overflow: hidden;
            }}
            .mg-hero::after {{
                content: ""; position: absolute; top: -60px; right: -60px;
                width: 220px; height: 220px; border-radius: 50%; background: rgba(255,255,255,0.08);
            }}
            .mg-hero h1 {{ color: white !important; font-size: 2.3rem; margin-bottom: 0.3rem; }}
            .mg-hero p {{ color: rgba(255,255,255,0.92); font-size: 1.05rem; max-width: 720px; margin-bottom: 0; }}
            .mg-badge {{
                display: inline-block; background: rgba(255,255,255,0.16);
                border: 1px solid rgba(255,255,255,0.35); padding: 4px 14px; border-radius: 999px;
                font-size: 0.78rem; font-weight: 600; letter-spacing: .03em; margin-bottom: 14px;
            }}

            .mg-section-title {{
                font-family: 'Poppins', sans-serif; font-weight: 700; font-size: 1.35rem;
                margin: 1.6rem 0 0.8rem 0; color: #1F2430; display: flex; align-items: center; gap: 8px;
            }}

            .mg-card {{
                background: white; border-radius: 16px; padding: 1.25rem 1.4rem;
                border: 1px solid #ECEDF5; box-shadow: 0 4px 14px rgba(31, 36, 48, 0.05); height: 100%;
            }}
            .mg-card:hover {{ box-shadow: 0 10px 24px rgba(31, 36, 48, 0.10); transition: 0.2s; }}
            .mg-kpi-label {{
                font-size: 0.82rem; color: #6B7280; font-weight: 600; text-transform: uppercase;
                letter-spacing: .04em; margin-bottom: 6px;
            }}
            .mg-kpi-value {{
                font-family: 'Poppins', sans-serif; font-size: 1.9rem; font-weight: 800;
                color: #1F2430; line-height: 1.1;
            }}
            .mg-kpi-delta-up {{ color: {SUCCESS}; font-weight: 600; font-size: 0.85rem; }}
            .mg-kpi-delta-down {{ color: {DANGER}; font-weight: 600; font-size: 0.85rem; }}

            .mg-feature-card {{
                background: white; border-radius: 16px; padding: 1.4rem 1.5rem;
                border: 1px solid #ECEDF5; box-shadow: 0 4px 14px rgba(31,36,48,0.05); height: 100%;
            }}
            .mg-feature-icon {{ font-size: 1.7rem; margin-bottom: 8px; }}
            .mg-feature-title {{
                font-family: 'Poppins', sans-serif; font-weight: 700; font-size: 1.02rem;
                margin-bottom: 6px; color: #1F2430;
            }}
            .mg-feature-text {{ font-size: 0.88rem; color: #5B6270; line-height: 1.5; }}

            .mg-pill {{ display: inline-block; padding: 4px 14px; border-radius: 999px; font-weight: 700; font-size: 0.82rem; letter-spacing: .02em; }}
            .mg-pill-critical {{ background: #FEE2E2; color: #B91C1C; }}
            .mg-pill-high {{ background: #FEF3C7; color: #B45309; }}
            .mg-pill-medium {{ background: #FEF9C3; color: #854D0E; }}
            .mg-pill-low {{ background: #D1FAE5; color: #047857; }}

            .stButton>button {{ border-radius: 10px; font-weight: 600; border: none; padding: 0.55rem 1.3rem; }}
            div[data-testid="stFormSubmitButton"] button {{
                background: linear-gradient(120deg, {PRIMARY}, {ACCENT}); color: white; font-weight: 700;
                border-radius: 12px; padding: 0.7rem 1.4rem; width: 100%; font-size: 1.02rem;
            }}

            section[data-testid="stSidebar"] {{ background: linear-gradient(180deg, #1F2049 0%, #302B63 100%); }}
            section[data-testid="stSidebar"] * {{ color: #E5E4FF !important; }}
            .mg-sidebar-title {{ font-family: 'Poppins', sans-serif; font-weight: 800; font-size: 1.25rem; color: white !important; }}

            div[data-testid="stDataFrame"] {{ border-radius: 12px; overflow: hidden; }}
            hr {{ border-color: #ECEDF5; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def hero(title, subtitle, badge="MediGuard AI"):
    st.markdown(
        f"""<div class="mg-hero"><div class="mg-badge">🛡️ {badge}</div>
        <h1>{title}</h1><p>{subtitle}</p></div>""",
        unsafe_allow_html=True,
    )


def section_title(text, icon=""):
    st.markdown(f'<div class="mg-section-title">{icon} {text}</div>', unsafe_allow_html=True)


def kpi_card(label, value, delta=None, delta_positive=True):
    delta_html = ""
    if delta:
        cls = "mg-kpi-delta-up" if delta_positive else "mg-kpi-delta-down"
        arrow = "▲" if delta_positive else "▼"
        delta_html = f'<div class="{cls}">{arrow} {delta}</div>'
    st.markdown(
        f"""<div class="mg-card"><div class="mg-kpi-label">{label}</div>
        <div class="mg-kpi-value">{value}</div>{delta_html}</div>""",
        unsafe_allow_html=True,
    )


def feature_card(icon, title, text):
    st.markdown(
        f"""<div class="mg-feature-card"><div class="mg-feature-icon">{icon}</div>
        <div class="mg-feature-title">{title}</div><div class="mg-feature-text">{text}</div></div>""",
        unsafe_allow_html=True,
    )


def risk_pill(level):
    level = str(level)
    cls = {"Critical": "mg-pill-critical", "High": "mg-pill-high",
           "Medium": "mg-pill-medium", "Low": "mg-pill-low"}.get(level, "mg-pill-medium")
    return f'<span class="mg-pill {cls}">{level} Risk</span>'


def sensitivity_control(key: str) -> float:
    """
    Plain-language replacement for the old 'risk flag threshold' slider.
    Tucked into a collapsed, optional expander so a non-technical user
    never has to see a raw probability number to use the app.
    """
    options = {
        "Relaxed — only flag the most obvious cases": 0.50,
        "Balanced — recommended for most teams": DEFAULT_THRESHOLD,
        "Strict — flag anything even slightly suspicious": 0.15,
    }
    with st.sidebar.expander("⚙️ Adjust sensitivity (optional)", expanded=False):
        st.caption("Don't worry about this unless you want to change how many claims get flagged.")
        choice = st.radio(
            "How cautious should MediGuard be?",
            list(options.keys()),
            index=1,
            key=f"sens_{key}",
            label_visibility="collapsed",
        )
    return options[choice]


# =====================================================================
# 2. DATA LOADING & FEATURE ENGINEERING
#    (reproduces the training-notebook pipeline exactly)
# =====================================================================
@st.cache_data(show_spinner=False)
def load_raw_data():
    claims = pd.read_csv(os.path.join(DATA_DIR, "claims.csv"))
    patients = pd.read_csv(os.path.join(DATA_DIR, "patients.csv"))
    providers = pd.read_csv(os.path.join(DATA_DIR, "providers.csv"))
    return claims, patients, providers


def merge_datasets(claims, patients, providers):
    return claims.merge(patients, on="patient_id", how="left").merge(
        providers, on="provider_id", how="left", suffixes=("_patient", "_provider")
    )


@st.cache_resource(show_spinner=False)
def compute_reference_stats():
    claims, patients, providers = load_raw_data()
    df = merge_datasets(claims, patients, providers)

    pay_q90 = df["paid_amount"].quantile(0.90)
    vol_q75 = df["avg_monthly_claim_volume"].quantile(0.75)

    specialty_rate = df.groupby("specialty")["is_fraud"].mean()
    high_risk_specialties = specialty_rate[specialty_rate > specialty_rate.mean()].index.tolist()

    procedure_rate = df.groupby("procedure_code")["is_fraud"].mean()
    overall_rate = df["is_fraud"].mean()
    high_risk_procedures = procedure_rate[procedure_rate > overall_rate * 1.2].index.tolist()

    return {
        "pay_q90": float(pay_q90),
        "vol_q75": float(vol_q75),
        "high_risk_specialties": high_risk_specialties,
        "high_risk_procedures": high_risk_procedures,
        "overall_fraud_rate": float(overall_rate),
        "billed_median": float(df["billed_amount"].median()),
        "paid_median": float(df["paid_amount"].median()),
    }


def engineer_features(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    df = df.copy()

    df["service_date"] = pd.to_datetime(df["service_date"], errors="coerce")
    df["claim_submission_date"] = pd.to_datetime(df["claim_submission_date"], errors="coerce")
    df["enrollment_date"] = pd.to_datetime(df["enrollment_date"], errors="coerce")

    df["service_year"] = df["service_date"].dt.year
    df["service_month"] = df["service_date"].dt.month
    df["service_day"] = df["service_date"].dt.day
    df["service_weekday"] = df["service_date"].dt.weekday

    df["submission_year"] = df["claim_submission_date"].dt.year
    df["submission_month"] = df["claim_submission_date"].dt.month
    df["submission_day"] = df["claim_submission_date"].dt.day

    df["enrollment_year"] = df["enrollment_date"].dt.year
    df["enrollment_month"] = df["enrollment_date"].dt.month

    df["billing_gap"] = df["billed_amount"] - df["paid_amount"]
    df["allowed_gap"] = df["billed_amount"] - df["allowed_amount"]
    df["payment_ratio"] = df["paid_amount"] / (df["billed_amount"] + 1)
    df["allowed_ratio"] = df["allowed_amount"] / (df["billed_amount"] + 1)
    df["claim_markup"] = df["billed_amount"] / (df["allowed_amount"] + 1)

    df["high_value_claim"] = (df["paid_amount"] >= stats["pay_q90"]).astype(int)
    df["high_volume_provider"] = (df["avg_monthly_claim_volume"] >= stats["vol_q75"]).astype(int)
    df["repeat_patient"] = (df["prior_provider_patient_visits"] >= 3).astype(int)

    df["provider_experience"] = pd.cut(
        df["years_active"], bins=[0, 5, 10, 20, 50], labels=["New", "Junior", "Experienced", "Senior"]
    )

    df["high_risk_specialty"] = df["specialty"].isin(stats["high_risk_specialties"]).astype(int)
    df["fast_submission"] = (df["days_service_to_submission"] <= 3).astype(int)

    df["provider_risk_score"] = df["prior_audit_flags"] * df["avg_monthly_claim_volume"]
    df["claims_per_year"] = (df["avg_monthly_claim_volume"] * 12) / (df["years_active"] + 1)

    df["billing_per_unit"] = df["billed_amount"] / (df["units_billed"] + 1)
    df["payment_per_unit"] = df["paid_amount"] / (df["units_billed"] + 1)

    df["high_risk_provider"] = (
        (df["prior_audit_flags"] >= 3) & (df["avg_monthly_claim_volume"] > 150)
    ).astype(int)
    df["large_claim_flag"] = (df["paid_amount"] > stats["pay_q90"]).astype(int)

    return df


@st.cache_data(show_spinner=False)
def get_master_dataset():
    claims, patients, providers = load_raw_data()
    df = merge_datasets(claims, patients, providers)
    stats = compute_reference_stats()
    return engineer_features(df, stats)


def build_single_claim_row(form_data: dict) -> pd.DataFrame:
    return pd.DataFrame([form_data])


# =====================================================================
# 3. MODEL UTILITIES
# =====================================================================
@st.cache_resource(show_spinner=False)
def load_model():
    return joblib.load(MODEL_PATH)


def predict_risk(df: pd.DataFrame, threshold: float = DEFAULT_THRESHOLD) -> pd.DataFrame:
    model = load_model()
    X = df[MODEL_FEATURES]
    proba = model.predict_proba(X)[:, 1]
    out = df.copy()
    out["fraud_probability"] = proba
    out["is_flagged"] = (proba >= threshold).astype(int)
    out["risk_level"] = pd.cut(
        proba, bins=[-0.01, 0.15, threshold, 0.7, 1.01],
        labels=["Low", "Medium", "High", "Critical"],
    )
    return out


def predict_single(row_df: pd.DataFrame, threshold: float = DEFAULT_THRESHOLD):
    model = load_model()
    X = row_df[MODEL_FEATURES]
    proba = float(model.predict_proba(X)[:, 1][0])
    flagged = proba >= threshold
    if proba >= 0.7:
        level = "Critical"
    elif proba >= threshold:
        level = "High"
    elif proba >= 0.15:
        level = "Medium"
    else:
        level = "Low"
    return proba, flagged, level


def generate_reasons(row: pd.Series, stats: dict, max_reasons: int = 5):
    reasons = []

    if row.get("prior_audit_flags", 0) and row["prior_audit_flags"] >= 1:
        reasons.append(f"⚠️ Provider has {int(row['prior_audit_flags'])} prior audit flag(s) on record")

    if row.get("high_risk_provider", 0) == 1:
        reasons.append("🏥 Provider matches a high-risk pattern (frequent audits + high claim volume)")

    if row.get("claim_markup", 0) and row["claim_markup"] >= 1.5:
        reasons.append("💰 Billed amount is significantly higher than the allowed amount (high markup)")

    if row.get("large_claim_flag", 0) == 1 or row.get("high_value_claim", 0) == 1:
        reasons.append("📈 Claim value is in the top 10% of all claims (unusually high billed amount)")

    if row.get("high_risk_specialty", 0) == 1:
        reasons.append(f"🩺 Provider specialty ({row.get('specialty', 'N/A')}) has a historically elevated fraud rate")

    proc = row.get("procedure_code")
    if proc is not None and proc in stats.get("high_risk_procedures", []):
        reasons.append(f"🧾 Procedure code {proc} is associated with elevated fraud risk")

    if row.get("fast_submission", 0) == 1:
        reasons.append("⏱️ Claim was submitted unusually quickly after the service date")

    if row.get("payment_ratio", 1) < 0.3:
        reasons.append("📉 Paid amount is unusually low relative to the billed amount")

    if row.get("network_status") == "Out-of-Network":
        reasons.append("🌐 Provider is out-of-network")

    if row.get("units_billed", 0) and row["units_billed"] >= 5:
        reasons.append(f"🔢 High number of units billed ({int(row['units_billed'])}) for a single claim")

    if row.get("repeat_patient", 0) == 1 and row.get("high_value_claim", 0) == 1:
        reasons.append("🔁 Frequent visits from this patient combined with a high-value claim")

    if not reasons:
        reasons.append("✅ No major red flags detected — claim aligns with typical billing patterns")

    return reasons[:max_reasons]


def recommendation_for(risk_level: str) -> str:
    mapping = {
        "Critical": "🚨 Escalate immediately for full manual audit and provider review.",
        "High": "🔎 Send for manual audit before payment approval.",
        "Medium": "🕵️ Flag for secondary review; monitor provider going forward.",
        "Low": "✅ Approve through standard processing — no audit required.",
    }
    return mapping.get(risk_level, "🔎 Send for manual audit before payment approval.")


# =====================================================================
# 4. REPORT UTILITIES (CSV / PDF)
# =====================================================================
def flagged_claims_csv(scored: pd.DataFrame) -> bytes:
    cols = ["claim_id", "provider_name", "specialty", "state_provider", "service_date",
            "billed_amount", "paid_amount", "fraud_probability", "risk_level"]
    out = scored[scored["is_flagged"] == 1][cols].sort_values("fraud_probability", ascending=False)
    return out.to_csv(index=False).encode("utf-8")


def full_dataset_csv(scored: pd.DataFrame) -> bytes:
    cols = ["claim_id", "provider_name", "specialty", "state_provider", "service_date",
            "billed_amount", "paid_amount", "fraud_probability", "risk_level", "is_flagged"]
    return scored[cols].to_csv(index=False).encode("utf-8")


class AuditPDF(FPDF):
    def header(self):
        self.set_fill_color(91, 95, 239)
        self.rect(0, 0, 210, 28, "F")
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "B", 18)
        self.set_xy(10, 8)
        self.cell(0, 10, "MediGuard - Fraud Audit Summary", ln=True)
        self.set_font("Helvetica", "", 10)
        self.set_xy(10, 18)
        self.cell(0, 6, f"Generated on {dt.date.today().strftime('%B %d, %Y')}", ln=True)
        self.ln(15)
        self.set_text_color(30, 30, 30)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(140, 140, 140)
        self.cell(0, 10, f"Page {self.page_no()} | MediGuard AI Fraud Detection Platform", align="C")


def generate_audit_pdf(scored: pd.DataFrame, threshold: float) -> bytes:
    total_claims = len(scored)
    flagged = scored[scored["is_flagged"] == 1]
    high_risk = len(flagged)
    fraud_rate = high_risk / total_claims * 100 if total_claims else 0
    loss_avoided = flagged["paid_amount"].sum()

    pdf = AuditPDF()
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(31, 36, 48)
    pdf.cell(0, 10, "Executive Summary", ln=True)
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(
        0, 6,
        f"This report summarizes fraud-risk scoring results across {total_claims:,} claims "
        f"using MediGuard's AI model at a risk threshold of {threshold:.2f}. "
        f"{high_risk:,} claims ({fraud_rate:.2f}%) were flagged as high-risk, representing "
        f"an estimated ${loss_avoided:,.2f} in potential loss avoided through early detection.",
    )
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 11)
    pdf.set_fill_color(246, 247, 251)
    kpis = [
        ("Total Claims", f"{total_claims:,}"),
        ("High-Risk Claims", f"{high_risk:,}"),
        ("Fraud Detection Rate", f"{fraud_rate:.2f}%"),
        ("Estimated Loss Avoided", f"${loss_avoided:,.2f}"),
    ]
    for label, value in kpis:
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(90, 8, label, border=1, fill=True)
        pdf.set_font("Helvetica", "", 10)
        pdf.cell(90, 8, value, border=1, ln=True)

    pdf.ln(6)
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 10, "Top 25 High-Risk Claims", ln=True)

    top = flagged.sort_values("fraud_probability", ascending=False).head(25)
    pdf.set_font("Helvetica", "B", 8.5)
    headers = ["Claim ID", "Provider", "State", "Billed ($)", "Risk %", "Risk Level"]
    widths = [30, 55, 15, 25, 20, 25]
    for h, w in zip(headers, widths):
        pdf.cell(w, 7, h, border=1, fill=True)
    pdf.ln()

    pdf.set_font("Helvetica", "", 8.5)
    for _, row in top.iterrows():
        pdf.cell(widths[0], 6.5, str(row["claim_id"]), border=1)
        pdf.cell(widths[1], 6.5, str(row["provider_name"])[:32], border=1)
        pdf.cell(widths[2], 6.5, str(row["state_provider"]), border=1)
        pdf.cell(widths[3], 6.5, f"${row['billed_amount']:,.0f}", border=1)
        pdf.cell(widths[4], 6.5, f"{row['fraud_probability']*100:.1f}%", border=1)
        pdf.cell(widths[5], 6.5, str(row["risk_level"]), border=1)
        pdf.ln()

    return pdf.output(dest="S").encode("latin-1")


# =====================================================================
# 5. PAGE RENDERERS
# =====================================================================
def page_home():
    hero(
        "Welcome to MediGuard",
        "An AI-powered co-pilot for healthcare claims teams — it reads every "
        "incoming claim, scores its fraud risk in real time, and tells auditors "
        "exactly why, so genuine claims move fast and suspicious ones get caught early.",
    )

    col1, col2 = st.columns([1.3, 1])
    with col1:
        section_title("What problem does it solve?", "🎯")
        st.markdown(
            """
            Healthcare insurers lose billions of dollars every year to fraudulent,
            wasteful, or abusive claims — upcoded procedures, phantom billing,
            inflated charges, and providers who quietly game the system.

            Manually reviewing every claim doesn't scale: auditors can only
            sample a tiny fraction of submissions, so most fraud slips through
            while honest claims sit in review queues.

            **MediGuard** flips this around. A machine-learning model trained on
            historical claims patterns scores *every single claim* the moment it
            arrives, so audit teams spend their time exactly where it matters —
            on the claims most likely to be fraudulent.
            """
        )
    with col2:
        section_title("Business impact", "💼")
        st.markdown(
            """
            <div class="mg-feature-card">
            <ul style="padding-left:1.1rem; line-height:2; font-size:0.92rem; color:#3A3F4B;">
                <li>📉 Reduce fraud-related payout losses</li>
                <li>⚡ Cut manual review time via automated triage</li>
                <li>🎯 Focus auditors on high-probability fraud cases</li>
                <li>🤝 Speed up approvals for genuinely low-risk claims</li>
                <li>📊 Give managers real-time visibility into provider risk</li>
            </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    section_title("How it works", "⚙️")
    w1, w2, w3, w4 = st.columns(4)
    steps = [
        ("📥", "1. A claim comes in", "Billing, patient, and provider details are recorded for the claim."),
        ("🧮", "2. MediGuard studies it", "It quietly checks dozens of patterns — billing amounts, timing, and provider history."),
        ("🤖", "3. It gives a risk score", "Every claim gets a plain risk level: Low, Medium, High, or Critical."),
        ("🧑‍⚕️", "4. You decide", "High-risk claims come with plain-English reasons, so you can review and act with confidence."),
    ]
    for col, (icon, title, text) in zip([w1, w2, w3, w4], steps):
        with col:
            feature_card(icon, title, text)

    st.write("")
    section_title("What you can do here", "✨")
    f1, f2, f3 = st.columns(3)
    with f1:
        feature_card("📊", "See the Overview", "One glance tells you how many claims came in, how many look risky, and roughly how much money that saves you.")
        feature_card("🔍", "Search Claims", "Look up any claim by ID, state, provider, or date — like searching a spreadsheet, but no spreadsheet needed.")
    with f2:
        feature_card("➕", "Check a New Claim", "Type in the details of a claim and click one button to get an instant answer: safe to pay, or worth a closer look.")
        feature_card("🏥", "See Risky Providers", "Find out which providers, specialties, or states have the most flagged claims.")
    with f3:
        feature_card("📥", "Download Reports", "Get a spreadsheet of flagged claims, or a ready-to-share PDF summary, in one click.")
        feature_card("❓", "Help", "Simple answers to 'how does this work?' — no technical background needed.")

    st.write("")
    section_title("Quick navigation", "🧭")
    n1, n2, n3, n4 = st.columns(4)
    page_targets = {
        "📊 See the Overview": "📊 Overview",
        "🔍 Search Claims": "🔍 Search Claims",
        "➕ Check a New Claim": "➕ Check a New Claim",
        "🏥 See Risky Providers": "🏥 Risky Providers",
        "📥 Download Reports": "📥 Download Reports",
        "❓ Help & FAQs": "❓ Help",
    }
    cols = [n1, n2, n3, n1, n2, n3]
    for (label, target), col in zip(page_targets.items(), cols):
        with col:
            if st.button(label, key=f"nav_{target}", width="stretch"):
                st.session_state["nav_page"] = target
                st.rerun()
    with n4:
        with st.spinner("Loading live snapshot..."):
            df = get_master_dataset()
        st.markdown(
            f"""<div class="mg-card"><div class="mg-kpi-label">Claims in system</div>
            <div class="mg-kpi-value">{len(df):,}</div></div>""",
            unsafe_allow_html=True,
        )

    st.write("")
    st.info("👈 Use the sidebar to jump to any page, or click the quick-navigation buttons above.", icon="💡")


def page_dashboard():
    threshold = sensitivity_control("dash")

    hero(
        "📊 Overview",
        "A real-time, Power BI-style view of claims volume, fraud detection performance, "
        "and estimated financial impact across the entire book of business.",
    )

    with st.spinner("Scoring claims with the AI model..."):
        df = get_master_dataset()
        scored = predict_risk(df, threshold=threshold)

    total_claims = len(scored)
    high_risk = int((scored["risk_level"].isin(["High", "Critical"])).sum())
    fraud_rate = scored["is_flagged"].mean() * 100
    loss_avoided = scored.loc[scored["is_flagged"] == 1, "paid_amount"].sum()
    avg_conf = scored.loc[scored["is_flagged"] == 1, "fraud_probability"].mean() * 100 if high_risk else 0

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kpi_card("Total Claims", f"{total_claims:,}")
    with k2:
        kpi_card("High-Risk Claims", f"{high_risk:,}", f"{fraud_rate:.1f}% of total", delta_positive=False)
    with k3:
        kpi_card("Fraud Detection Rate", f"{fraud_rate:.2f}%")
    with k4:
        kpi_card("Estimated Loss Avoided", f"${loss_avoided:,.0f}", "if flagged claims are audited")

    st.write("")
    c1, c2 = st.columns([1, 1.4])
    with c1:
        section_title("Risk Distribution", "🥧")
        risk_counts = scored["risk_level"].value_counts().reindex(["Low", "Medium", "High", "Critical"]).fillna(0)
        colors = {"Low": "#10B981", "Medium": "#F59E0B", "High": "#F97316", "Critical": "#EF4444"}
        fig = go.Figure(data=[go.Pie(
            labels=risk_counts.index, values=risk_counts.values, hole=0.55,
            marker=dict(colors=[colors[l] for l in risk_counts.index]), textinfo="label+percent",
        )])
        fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), showlegend=True, height=340,
                           paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch")

    with c2:
        section_title("Claims Over Time", "📈")
        scored["service_month_year"] = pd.to_datetime(scored["service_date"]).dt.to_period("M").astype(str)
        monthly = scored.groupby("service_month_year").agg(
            total=("claim_id", "count"), flagged=("is_flagged", "sum")
        ).reset_index()
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=monthly["service_month_year"], y=monthly["total"],
                                   name="Total Claims", mode="lines+markers", line=dict(color="#5B5FEF", width=3)))
        fig2.add_trace(go.Scatter(x=monthly["service_month_year"], y=monthly["flagged"],
                                   name="High-Risk Claims", mode="lines+markers", line=dict(color="#EF4444", width=3)))
        fig2.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=340,
                            legend=dict(orientation="h", yanchor="bottom", y=1.02),
                            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                            xaxis_title=None, yaxis_title="Claims")
        st.plotly_chart(fig2, width="stretch")

    st.write("")
    c3, c4 = st.columns([1.6, 1])
    with c3:
        section_title("Recent High-Risk Claims", "🚨")
        recent = (
            scored[scored["risk_level"].isin(["High", "Critical"])]
            .sort_values("claim_submission_date", ascending=False)
            .head(10)[["claim_id", "provider_name", "state_provider", "billed_amount",
                       "fraud_probability", "risk_level", "claim_submission_date"]]
            .rename(columns={"claim_id": "Claim ID", "provider_name": "Provider", "state_provider": "State",
                              "billed_amount": "Billed ($)", "fraud_probability": "Risk Score",
                              "risk_level": "Risk", "claim_submission_date": "Submitted"})
        )
        recent["Risk Score"] = (recent["Risk Score"] * 100).round(1).astype(str) + "%"
        recent["Billed ($)"] = recent["Billed ($)"].map("${:,.2f}".format)
        st.dataframe(recent, width="stretch", hide_index=True, height=380)

    with c4:
        section_title("Alerts", "🔔")
        top_provider = (
            scored[scored["is_flagged"] == 1].groupby("provider_name")["claim_id"].count()
            .sort_values(ascending=False)
        )
        if len(top_provider) > 0:
            st.error(
                f"**{top_provider.index[0]}** has **{int(top_provider.iloc[0])}** flagged claims — "
                "consider a priority audit.", icon="🚨",
            )
        critical_count = int((scored["risk_level"] == "Critical").sum())
        if critical_count:
            st.warning(f"**{critical_count}** claims are in the **Critical** risk tier and need immediate review.", icon="⚠️")

        spike_state = (
            scored[scored["is_flagged"] == 1]["state_provider"].value_counts().idxmax()
            if scored["is_flagged"].sum() else None
        )
        if spike_state:
            st.info(f"Highest concentration of flagged claims is in **{spike_state}**.", icon="📍")

        st.success(
            f"Model is currently catching **{fraud_rate:.1f}%** of submitted claims as high-risk, "
            f"with an average confidence of **{avg_conf:.1f}%** on those flags.", icon="✅",
        )


def page_claim_explorer():
    with st.sidebar:
        pass

    hero(
        "🔍 Claim Explorer",
        "Search, filter, and drill into any claim in seconds — no more scrolling through raw CSV files.",
    )

    with st.spinner("Loading & scoring claims..."):
        df = get_master_dataset()
        scored = predict_risk(df, threshold=DEFAULT_THRESHOLD)
        stats = compute_reference_stats()

    section_title("Search & Filters", "🎛️")
    f1, f2, f3, f4, f5 = st.columns([1.3, 1, 1, 1, 1])
    with f1:
        claim_search = st.text_input("Search Claim ID", placeholder="e.g. CLM1050442")
    with f2:
        states = ["All"] + sorted(scored["state_provider"].dropna().unique().tolist())
        state_filter = st.selectbox("State", states)
    with f3:
        providers = ["All"] + sorted(scored["provider_name"].dropna().unique().tolist())
        provider_filter = st.selectbox("Provider", providers)
    with f4:
        date_range = st.date_input(
            "Date Range",
            value=(pd.to_datetime(scored["service_date"]).min(), pd.to_datetime(scored["service_date"]).max()),
        )
    with f5:
        risk_filter = st.multiselect("Risk Level", ["Low", "Medium", "High", "Critical"], default=[])

    filtered = scored.copy()
    if claim_search:
        filtered = filtered[filtered["claim_id"].str.contains(claim_search.strip(), case=False, na=False)]
    if state_filter != "All":
        filtered = filtered[filtered["state_provider"] == state_filter]
    if provider_filter != "All":
        filtered = filtered[filtered["provider_name"] == provider_filter]
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start, end = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
        sd = pd.to_datetime(filtered["service_date"])
        filtered = filtered[(sd >= start) & (sd <= end)]
    if risk_filter:
        filtered = filtered[filtered["risk_level"].isin(risk_filter)]

    st.caption(f"Showing **{len(filtered):,}** of **{len(scored):,}** claims")

    display_cols = ["claim_id", "provider_name", "specialty", "state_provider", "service_date",
                     "billed_amount", "paid_amount", "fraud_probability", "risk_level"]
    table = filtered[display_cols].rename(columns={
        "claim_id": "Claim ID", "provider_name": "Provider", "specialty": "Specialty",
        "state_provider": "State", "service_date": "Service Date", "billed_amount": "Billed ($)",
        "paid_amount": "Paid ($)", "fraud_probability": "Risk Score", "risk_level": "Risk Level",
    }).sort_values("Risk Score", ascending=False)
    table["Risk Score"] = (table["Risk Score"] * 100).round(1)

    st.dataframe(
        table.head(500), width="stretch", hide_index=True, height=420,
        column_config={
            "Billed ($)": st.column_config.NumberColumn(format="$%.2f"),
            "Paid ($)": st.column_config.NumberColumn(format="$%.2f"),
            "Risk Score": st.column_config.ProgressColumn("Risk Score (%)", min_value=0, max_value=100, format="%.1f%%"),
        },
    )
    if len(table) > 500:
        st.caption("Showing top 500 rows by risk score. Narrow your filters to see more specific results.")

    st.write("")
    section_title("View Claim Details", "📄")
    claim_ids = filtered["claim_id"].tolist()
    if claim_ids:
        selected_id = st.selectbox("Select a Claim ID to inspect", claim_ids)
        row = filtered[filtered["claim_id"] == selected_id].iloc[0]

        d1, d2 = st.columns([1.4, 1])
        with d1:
            st.markdown(f"#### Claim `{row['claim_id']}`  {risk_pill(row['risk_level'])}", unsafe_allow_html=True)
            info = pd.DataFrame({
                "Field": ["Provider", "Specialty", "Patient State", "Service Date", "Submission Date",
                          "Procedure", "Diagnosis Code", "Billed Amount", "Allowed Amount", "Paid Amount",
                          "Plan Type", "Network Status"],
                "Value": [
                    row["provider_name"], row["specialty"], row["state_patient"],
                    str(pd.to_datetime(row["service_date"]).date()),
                    str(pd.to_datetime(row["claim_submission_date"]).date()),
                    f"{row['procedure_code']} — {row.get('procedure_description', '')}",
                    row["diagnosis_code"], f"${row['billed_amount']:,.2f}",
                    f"${row['allowed_amount']:,.2f}", f"${row['paid_amount']:,.2f}",
                    row["plan_type"], row["network_status"],
                ],
            })
            st.dataframe(info, hide_index=True, width="stretch", height=420)

        with d2:
            st.metric("Risk Score", f"{row['fraud_probability']*100:.1f}%")
            st.markdown(risk_pill(row["risk_level"]), unsafe_allow_html=True)
            st.write("")
            st.markdown("**Why this score?**")
            for reason in generate_reasons(row, stats):
                st.markdown(f"- {reason}")
            st.write("")
            st.markdown(f"**Recommendation:** {recommendation_for(str(row['risk_level']))}")
    else:
        st.warning("No claims match your current filters. Try widening your search.")


def page_predict_new_claim():
    threshold = sensitivity_control("predict")

    hero(
        "➕ Check a New Claim",
        "Fill in the claim details below and click one button to get an instant answer: "
        "is this claim safe to pay, or does it need a closer look?",
    )

    claims_raw, patients_raw, providers_raw = load_raw_data()
    stats = compute_reference_stats()

    procedure_lookup = claims_raw[["procedure_code", "procedure_description"]].drop_duplicates()
    procedure_lookup = dict(zip(procedure_lookup["procedure_code"], procedure_lookup["procedure_description"]))
    diagnosis_codes = sorted(claims_raw["diagnosis_code"].unique().tolist())
    place_of_service_opts = sorted(claims_raw["place_of_service"].dropna().unique().tolist())
    modifier_opts = ["(none)"] + sorted(claims_raw["modifier_code"].dropna().unique().tolist())
    plan_types = sorted(patients_raw["plan_type"].unique().tolist())
    patient_states = sorted(patients_raw["state"].unique().tolist())
    specialties = sorted(providers_raw["specialty"].unique().tolist())
    provider_types = sorted(providers_raw["provider_type"].unique().tolist())
    network_statuses = sorted(providers_raw["network_status"].unique().tolist())
    provider_states = sorted(providers_raw["state"].unique().tolist())

    with st.form("predict_claim_form"):
        section_title("Patient Information", "🧑‍⚕️")
        use_existing_patient = st.checkbox("Autofill from an existing patient record", value=False)
        if use_existing_patient:
            pid = st.selectbox("Patient ID", patients_raw["patient_id"].tolist())
            prow = patients_raw[patients_raw["patient_id"] == pid].iloc[0]
            p1, p2, p3, p4 = st.columns(4)
            age = p1.number_input("Age", 0, 120, int(prow["age"]))
            gender = p2.selectbox("Gender", ["M", "F"], index=["M", "F"].index(prow["gender"]))
            state_patient = p3.selectbox("Patient State", patient_states, index=patient_states.index(prow["state"]))
            plan_type = p4.selectbox("Plan Type", plan_types, index=plan_types.index(prow["plan_type"]))
            chronic_condition_count = st.slider("Chronic Condition Count", 0, 10, int(prow["chronic_condition_count"]))
            enrollment_date = pd.to_datetime(prow["enrollment_date"]).date()
        else:
            p1, p2, p3, p4 = st.columns(4)
            age = p1.number_input("Age", 0, 120, 45)
            gender = p2.selectbox("Gender", ["M", "F"])
            state_patient = p3.selectbox("Patient State", patient_states)
            plan_type = p4.selectbox("Plan Type", plan_types)
            chronic_condition_count = st.slider("Chronic Condition Count", 0, 10, 1)
            enrollment_date = st.date_input("Enrollment Date", dt.date(2021, 1, 1))
        prior_provider_patient_visits = st.slider("Prior Visits with this Provider", 0, 30, 1)

        st.markdown("---")
        section_title("Provider Information", "🏥")
        use_existing_provider = st.checkbox("Autofill from an existing provider record", value=False)
        if use_existing_provider:
            provider_name_sel = st.selectbox("Provider", sorted(providers_raw["provider_name"].unique().tolist()))
            prov = providers_raw[providers_raw["provider_name"] == provider_name_sel].iloc[0]
            provider_name = prov["provider_name"]
            pr1, pr2, pr3, pr4 = st.columns(4)
            specialty = pr1.selectbox("Specialty", specialties, index=specialties.index(prov["specialty"]))
            provider_type = pr2.selectbox("Provider Type", provider_types, index=provider_types.index(prov["provider_type"]))
            state_provider = pr3.selectbox("Provider State", provider_states, index=provider_states.index(prov["state"]))
            network_status = pr4.selectbox("Network Status", network_statuses, index=network_statuses.index(prov["network_status"]))
            pr5, pr6 = st.columns(2)
            years_active = pr5.slider("Years Active", 0, 35, int(prov["years_active"]))
            avg_monthly_claim_volume = pr6.slider("Avg Monthly Claim Volume", 0, 200, int(prov["avg_monthly_claim_volume"]))
            prior_audit_flags = st.slider("Prior Audit Flags", 0, 10, int(prov["prior_audit_flags"]))
        else:
            provider_name = st.text_input("Provider Name", "New Provider")
            pr1, pr2, pr3, pr4 = st.columns(4)
            specialty = pr1.selectbox("Specialty", specialties)
            provider_type = pr2.selectbox("Provider Type", provider_types)
            state_provider = pr3.selectbox("Provider State", provider_states)
            network_status = pr4.selectbox("Network Status", network_statuses)
            pr5, pr6 = st.columns(2)
            years_active = pr5.slider("Years Active", 0, 35, 5)
            avg_monthly_claim_volume = pr6.slider("Avg Monthly Claim Volume", 0, 200, 40)
            prior_audit_flags = st.slider("Prior Audit Flags", 0, 10, 0)

        st.markdown("---")
        section_title("Claim Details", "🧾")
        c1, c2 = st.columns(2)
        service_date = c1.date_input("Service Date", dt.date.today() - dt.timedelta(days=5))
        claim_submission_date = c2.date_input("Claim Submission Date", dt.date.today())

        c3, c4 = st.columns(2)
        procedure_code = c3.selectbox(
            "Procedure Code", list(procedure_lookup.keys()),
            format_func=lambda x: f"{x} — {procedure_lookup[x]}",
        )
        diagnosis_code = c4.selectbox("Diagnosis Code", diagnosis_codes)

        c5, c6, c7 = st.columns(3)
        place_of_service = c5.selectbox("Place of Service", place_of_service_opts)
        units_billed = c6.number_input("Units Billed", 1, 50, 1)
        modifier_code = c7.selectbox("Modifier Code", modifier_opts)

        c8, c9, c10 = st.columns(3)
        billed_amount = c8.number_input("Billed Amount ($)", 0.0, 100000.0, 250.0, step=10.0)
        allowed_amount = c9.number_input("Allowed Amount ($)", 0.0, 100000.0, 180.0, step=10.0)
        paid_amount = c10.number_input("Paid Amount ($)", 0.0, 100000.0, 160.0, step=10.0)

        submitted = st.form_submit_button("🔮 Predict Fraud Risk")

    if submitted:
        days_gap = (claim_submission_date - service_date).days
        form_data = {
            "claim_id": "NEW-CLAIM", "provider_id": "PRV-NEW", "patient_id": "PAT-NEW",
            "service_date": pd.Timestamp(service_date),
            "claim_submission_date": pd.Timestamp(claim_submission_date),
            "days_service_to_submission": max(days_gap, 0),
            "procedure_code": procedure_code,
            "procedure_description": procedure_lookup[procedure_code],
            "diagnosis_code": diagnosis_code, "place_of_service": place_of_service,
            "units_billed": units_billed,
            "modifier_code": None if modifier_code == "(none)" else modifier_code,
            "billed_amount": billed_amount, "allowed_amount": allowed_amount, "paid_amount": paid_amount,
            "prior_provider_patient_visits": prior_provider_patient_visits,
            "age": age, "gender": gender, "state_patient": state_patient, "plan_type": plan_type,
            "chronic_condition_count": chronic_condition_count,
            "enrollment_date": pd.Timestamp(enrollment_date),
            "provider_name": provider_name, "npi_number": 0, "specialty": specialty,
            "provider_type": provider_type, "state_provider": state_provider,
            "years_active": years_active, "network_status": network_status,
            "avg_monthly_claim_volume": avg_monthly_claim_volume, "prior_audit_flags": prior_audit_flags,
        }

        row_df = build_single_claim_row(form_data)
        engineered = engineer_features(row_df, stats)
        proba, flagged, level = predict_single(engineered, threshold=threshold)
        reasons = generate_reasons(engineered.iloc[0], stats)
        recommendation = recommendation_for(level)

        st.write("")
        st.markdown("## 🔎 Prediction Result")
        r1, r2, r3 = st.columns([1, 1, 1.6])
        with r1:
            st.markdown("**Risk Level**")
            st.markdown(f'<div style="font-size:1.7rem; font-weight:800;">{risk_pill(level)}</div>', unsafe_allow_html=True)
        with r2:
            st.markdown("**Confidence**")
            st.markdown(f'<div style="font-size:1.9rem; font-weight:800; color:#1F2430;">{proba*100:.1f}%</div>', unsafe_allow_html=True)
            st.progress(min(max(proba, 0.0), 1.0))
        with r3:
            st.markdown("**Recommendation**")
            if level in ("Critical", "High"):
                st.error(recommendation, icon="🚨" if level == "Critical" else "🔎")
            elif level == "Medium":
                st.warning(recommendation, icon="🕵️")
            else:
                st.success(recommendation, icon="✅")

        st.markdown("### 🧠 Reason")
        st.markdown("\n".join([f"- {r}" for r in reasons]))

        with st.expander("View engineered feature values used by the model"):
            show_cols = ["billing_gap", "allowed_gap", "payment_ratio", "allowed_ratio", "claim_markup",
                         "provider_risk_score", "claims_per_year", "billing_per_unit", "payment_per_unit",
                         "high_risk_provider", "large_claim_flag", "high_risk_specialty", "fast_submission"]
            st.dataframe(engineered[show_cols].T.rename(columns={0: "Value"}), width="stretch")
    else:
        st.info("Fill in the form above and click **Predict Fraud Risk** to see the AI verdict.", icon="👆")


def page_provider_intelligence():
    threshold = sensitivity_control("prov")

    hero(
        "🏥 Risky Providers",
        "See which providers, specialties, and states have the most flagged claims — "
        "so you know where to focus attention first.",
    )

    with st.spinner("Analyzing provider risk..."):
        df = get_master_dataset()
        scored = predict_risk(df, threshold=threshold)

    provider_summary = (
        scored.groupby(["provider_id", "provider_name", "specialty", "state_provider", "network_status"])
        .agg(total_claims=("claim_id", "count"), flagged_claims=("is_flagged", "sum"),
             avg_risk_score=("fraud_probability", "mean"), total_billed=("billed_amount", "sum"),
             prior_audit_flags=("prior_audit_flags", "max"))
        .reset_index()
    )
    provider_summary["fraud_pct"] = (provider_summary["flagged_claims"] / provider_summary["total_claims"] * 100).round(1)
    provider_summary = provider_summary.sort_values("fraud_pct", ascending=False)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kpi_card("Total Providers", f"{provider_summary.shape[0]:,}")
    with k2:
        kpi_card("Providers w/ Flags", f"{(provider_summary['flagged_claims']>0).sum():,}")
    with k3:
        kpi_card("Avg Fraud % per Provider", f"{provider_summary['fraud_pct'].mean():.1f}%")
    with k4:
        kpi_card("Out-of-Network Providers", f"{(provider_summary['network_status']=='Out-of-Network').sum():,}")

    st.write("")
    section_title("Top Risky Providers", "🚩")
    top_n = st.slider("Show top N providers by fraud %", 5, 30, 10)
    top_providers = provider_summary[provider_summary["total_claims"] >= 5].head(top_n)

    fig = px.bar(
        top_providers.sort_values("fraud_pct"), x="fraud_pct", y="provider_name", orientation="h",
        color="fraud_pct", color_continuous_scale=["#10B981", "#F59E0B", "#EF4444"],
        labels={"fraud_pct": "Flagged Claim %", "provider_name": "Provider"},
        hover_data=["specialty", "state_provider", "total_claims", "prior_audit_flags"],
    )
    fig.update_layout(height=430, margin=dict(t=10, b=10, l=10, r=10), coloraxis_showscale=False,
                       paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, width="stretch")

    st.dataframe(
        top_providers[["provider_name", "specialty", "state_provider", "network_status",
                        "total_claims", "flagged_claims", "fraud_pct", "prior_audit_flags", "total_billed"]]
        .rename(columns={"provider_name": "Provider", "specialty": "Specialty", "state_provider": "State",
                          "network_status": "Network", "total_claims": "Total Claims", "flagged_claims": "Flagged",
                          "fraud_pct": "Flagged %", "prior_audit_flags": "Prior Audits", "total_billed": "Total Billed ($)"}),
        width="stretch", hide_index=True,
        column_config={"Total Billed ($)": st.column_config.NumberColumn(format="$%.0f")},
    )

    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        section_title("State-wise Distribution", "🗺️")
        state_summary = scored.groupby("state_provider").agg(
            total_claims=("claim_id", "count"), flagged=("is_flagged", "sum")
        ).reset_index()
        state_summary["fraud_pct"] = (state_summary["flagged"] / state_summary["total_claims"] * 100).round(1)
        fig_state = px.bar(
            state_summary.sort_values("fraud_pct", ascending=False), x="state_provider", y="fraud_pct",
            color="fraud_pct", color_continuous_scale=["#10B981", "#F59E0B", "#EF4444"],
            labels={"state_provider": "State", "fraud_pct": "Flagged Claim %"},
        )
        fig_state.update_layout(height=380, margin=dict(t=10, b=10, l=10, r=10), coloraxis_showscale=False,
                                 paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_state, width="stretch")

    with c2:
        section_title("Specialty Analysis", "🩺")
        spec_summary = scored.groupby("specialty").agg(
            total_claims=("claim_id", "count"), flagged=("is_flagged", "sum")
        ).reset_index()
        spec_summary["fraud_pct"] = (spec_summary["flagged"] / spec_summary["total_claims"] * 100).round(1)
        fig_spec = px.bar(
            spec_summary.sort_values("fraud_pct", ascending=False), x="fraud_pct", y="specialty",
            orientation="h", color="fraud_pct", color_continuous_scale=["#10B981", "#F59E0B", "#EF4444"],
            labels={"specialty": "Specialty", "fraud_pct": "Flagged Claim %"},
        )
        fig_spec.update_layout(height=380, margin=dict(t=10, b=10, l=10, r=10), coloraxis_showscale=False,
                                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_spec, width="stretch")


def page_reports():
    threshold = sensitivity_control("report")

    hero(
        "📥 Download Reports",
        "Get the flagged claims, the full claim list, or a ready-to-share PDF summary — "
        "in one click, no spreadsheets required.",
    )

    with st.spinner("Preparing report data..."):
        df = get_master_dataset()
        scored = predict_risk(df, threshold=threshold)

    flagged = scored[scored["is_flagged"] == 1]

    k1, k2, k3 = st.columns(3)
    with k1:
        kpi_card("Claims Ready to Export", f"{len(scored):,}")
    with k2:
        kpi_card("Flagged for Audit", f"{len(flagged):,}")
    with k3:
        kpi_card("Estimated Loss Avoided", f"${flagged['paid_amount'].sum():,.0f}")

    st.write("")
    section_title("Download Options", "⬇️")
    d1, d2, d3 = st.columns(3)
    with d1:
        st.markdown("#### 📄 Flagged Claims (CSV)")
        st.caption("Only the claims currently flagged as High or Critical risk.")
        st.download_button("Download CSV", data=flagged_claims_csv(scored),
                            file_name="mediguard_flagged_claims.csv", mime="text/csv", width="stretch")
    with d2:
        st.markdown("#### 🗂️ Full Scored Dataset (CSV)")
        st.caption("Every claim in the system with its risk score and level attached.")
        st.download_button("Download CSV", data=full_dataset_csv(scored),
                            file_name="mediguard_all_claims_scored.csv", mime="text/csv", width="stretch")
    with d3:
        st.markdown("#### 🧾 Audit Summary (PDF)")
        st.caption("An executive-ready summary with KPIs and the top 25 highest-risk claims.")
        st.download_button("Download PDF", data=generate_audit_pdf(scored, threshold),
                            file_name="mediguard_audit_summary.pdf", mime="application/pdf", width="stretch")

    st.write("")
    section_title("Preview — Claims Included in Export", "👀")
    preview_cols = ["claim_id", "provider_name", "state_provider", "billed_amount", "fraud_probability", "risk_level"]
    preview = flagged[preview_cols].sort_values("fraud_probability", ascending=False).rename(columns={
        "claim_id": "Claim ID", "provider_name": "Provider", "state_provider": "State",
        "billed_amount": "Billed ($)", "fraud_probability": "Risk Score", "risk_level": "Risk Level",
    })
    preview["Risk Score"] = (preview["Risk Score"] * 100).round(1)
    st.dataframe(
        preview, width="stretch", hide_index=True, height=420,
        column_config={
            "Billed ($)": st.column_config.NumberColumn(format="$%.2f"),
            "Risk Score": st.column_config.ProgressColumn("Risk Score (%)", min_value=0, max_value=100, format="%.1f%%"),
        },
    )


def page_about():
    hero(
        "❓ Help",
        "Simple answers to the questions people usually ask about MediGuard.",
    )

    section_title("What does this tool do?", "🎯")
    st.markdown(
        """
        MediGuard looks at every healthcare claim and tells you how likely it is to be
        **fraudulent** — before anyone pays it out. Instead of your team having to check
        claims one by one, MediGuard checks all of them instantly and points you toward
        the ones that need a closer look, so genuine claims can move through quickly.
        """
    )

    section_title("Where does the information come from?", "🗃️")
    st.markdown(
        "MediGuard looks at three things about every claim: the claim itself "
        "(what was billed and paid), the patient, and the provider who submitted it."
    )

    section_title("How does it decide what's risky?", "🤖")
    st.markdown(
        """
        MediGuard was trained on thousands of past claims — including ones that were
        confirmed as fraudulent — so it learned the patterns that tend to show up in
        risky claims (things like unusual billing amounts, fast turnarounds, or a
        provider's history). It uses that experience to give every new claim a plain
        risk level: **Low, Medium, High, or Critical.**
        """
    )

    section_title("Common questions", "💬")
    with st.expander("Is MediGuard always right?"):
        st.markdown(
            "No tool is perfect. MediGuard is a first pass to help you prioritize — "
            "it flags claims worth a closer look, but a person should always make the "
            "final call on anything flagged as High or Critical risk."
        )
    with st.expander("What should I do with a flagged claim?"):
        st.markdown(
            "Open it in **Search Claims** to see the reasons it was flagged, then follow "
            "the recommendation shown (e.g. send it for audit, or approve as normal)."
        )
    with st.expander("Can I change how strict the flagging is?"):
        st.markdown(
            "Yes — look for **⚙️ Adjust sensitivity** in the sidebar on the Overview, "
            "Search Claims, Check a New Claim, Risky Providers, and Download Reports pages."
        )

    st.write("")
    with st.expander("🔧 Technical details (for IT / analysts)"):
        st.markdown(
            """
            **Data:** Three source tables — `claims.csv` (60,000 claim records with
            procedure/diagnosis codes, billed/allowed/paid amounts, timing, and the
            fraud label), `patients.csv` (demographics, plan type, chronic conditions,
            enrollment date), and `providers.csv` (specialty, provider type, years
            active, network status, claim volume, prior audit flags). These are joined
            on `patient_id` / `provider_id` into a single dataset, from which 35+
            engineered features are derived (billing ratios, provider-behaviour
            signals, timing signals).

            **Model:** Logistic Regression, Decision Tree, Random Forest, and XGBoost
            were trained and compared inside a scikit-learn pipeline (imputation →
            scaling / one-hot encoding → classifier), ranked by F2-score (which weighs
            recall higher than precision, since missing real fraud is costlier than a
            false alarm). XGBoost was selected as the best performer, and its decision
            threshold was tuned on a precision/recall sweep.
            """
        )

        with st.spinner("Computing live model performance on the historical dataset..."):
            df = get_master_dataset()
            scored = predict_risk(df, threshold=DEFAULT_THRESHOLD)
            y_true = scored["is_fraud"]
            y_prob = scored["fraud_probability"]
            y_pred = scored["is_flagged"]

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            kpi_card("ROC-AUC", f"{roc_auc_score(y_true, y_prob):.3f}")
        with m2:
            kpi_card("Precision", f"{precision_score(y_true, y_pred):.3f}")
        with m3:
            kpi_card("Recall", f"{recall_score(y_true, y_pred):.3f}")
        with m4:
            kpi_card("F2-Score", f"{fbeta_score(y_true, y_pred, beta=2):.3f}")
        st.caption(f"Metrics computed on the full historical dataset at the default risk threshold of {DEFAULT_THRESHOLD:.2f}.")

        st.markdown("**Built with:** Python, XGBoost, scikit-learn, Streamlit, Plotly, and Pandas.")


# =====================================================================
# 5b. STARTUP FILE CHECKS
# =====================================================================
def check_required_files():
    missing = []
    for fname in ["claims.csv", "patients.csv", "providers.csv"]:
        if not os.path.exists(os.path.join(DATA_DIR, fname)):
            missing.append(f"data/{fname}")
    if not os.path.exists(MODEL_PATH):
        missing.append("best_model.pkl (looked next to app.py and in a models/ subfolder)")

    if missing:
        st.error("🚫 MediGuard can't start because some required files are missing:")
        for m in missing:
            st.markdown(f"- `{m}`")
        st.info(
            f"Expected layout next to **app.py** (current folder: `{BASE_DIR}`):\n\n"
            "```\n"
            "app.py\n"
            "best_model.pkl\n"
            "data/\n"
            "    claims.csv\n"
            "    patients.csv\n"
            "    providers.csv\n"
            "```"
        )
        st.stop()


check_required_files()


# =====================================================================
# 6. NAVIGATION / MAIN ROUTER
# =====================================================================
inject_global_css()

PAGES = {
    "🏠 Home": page_home,
    "📊 Overview": page_dashboard,
    "🔍 Search Claims": page_claim_explorer,
    "➕ Check a New Claim": page_predict_new_claim,
    "🏥 Risky Providers": page_provider_intelligence,
    "📥 Download Reports": page_reports,
    "❓ Help": page_about,
}

if "nav_page" not in st.session_state:
    st.session_state["nav_page"] = "🏠 Home"

with st.sidebar:
    st.markdown('<div class="mg-sidebar-title">🛡️ MediGuard</div>', unsafe_allow_html=True)
    st.caption("AI Claims Fraud Detection Platform")
    st.markdown("---")
    selected = st.radio(
        "Navigate",
        list(PAGES.keys()),
        index=list(PAGES.keys()).index(st.session_state["nav_page"]),
        label_visibility="collapsed",
    )
    st.session_state["nav_page"] = selected
    st.markdown("---")
    st.caption("Built with XGBoost + Streamlit")

PAGES[st.session_state["nav_page"]]()
