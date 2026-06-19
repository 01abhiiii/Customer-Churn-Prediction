import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load model and scaler
model = joblib.load("churn_model.pkl")
scaler = joblib.load("scaler.pkl")

st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide"
)

# ── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Base & font ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ── Page background ── */
.stApp {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
}

/* ── Main header ── */
.hero-title {
    font-size: 2.4rem;
    font-weight: 700;
    color: #f8fafc;
    margin-bottom: 0.2rem;
    letter-spacing: -0.5px;
}
.hero-subtitle {
    font-size: 1rem;
    color: #94a3b8;
    margin-bottom: 2rem;
}

/* ── Section cards ── */
.section-card {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 1.4rem 1.6rem 0.8rem;
    margin-bottom: 1.2rem;
}
.section-title {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 1.4px;
    text-transform: uppercase;
    color: #38bdf8;
    margin-bottom: 1rem;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid #334155;
}

/* ── Labels ── */
.stSelectbox label, .stSlider label, .stNumberInput label {
    color: #cbd5e1 !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
}

/* ── Selectbox ── */
.stSelectbox > div > div {
    background-color: #0f172a !important;
    border: 1px solid #334155 !important;
    border-radius: 8px !important;
    color: #f1f5f9 !important;
}
.stSelectbox > div > div:focus-within {
    border-color: #38bdf8 !important;
    box-shadow: 0 0 0 2px rgba(56,189,248,0.2) !important;
}

/* ── Slider ── */
.stSlider > div > div > div > div {
    background: #38bdf8 !important;
}

/* ── Number input ── */
.stNumberInput > div > div > input {
    background-color: #0f172a !important;
    border: 1px solid #334155 !important;
    border-radius: 8px !important;
    color: #f1f5f9 !important;
}
.stNumberInput > div > div > input:focus {
    border-color: #38bdf8 !important;
    box-shadow: 0 0 0 2px rgba(56,189,248,0.2) !important;
}

/* ── Predict button ── */
.stButton > button {
    background: linear-gradient(135deg, #0ea5e9, #6366f1) !important;
    color: white !important;
    font-size: 1rem !important;
    font-weight: 600 !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.75rem 2.5rem !important;
    width: 100% !important;
    letter-spacing: 0.4px;
    transition: opacity 0.2s ease;
    margin-top: 0.5rem;
}
.stButton > button:hover {
    opacity: 0.88 !important;
}

/* ── Result box ── */
.result-card {
    border-radius: 14px;
    padding: 1.8rem;
    margin-top: 1rem;
    text-align: center;
}
.result-card.high   { background: rgba(239,68,68,0.15);  border: 1px solid rgba(239,68,68,0.4); }
.result-card.medium { background: rgba(234,179,8,0.12);  border: 1px solid rgba(234,179,8,0.4); }
.result-card.low    { background: rgba(34,197,94,0.12);  border: 1px solid rgba(34,197,94,0.4); }

.result-label  { font-size: 0.75rem; font-weight: 600; letter-spacing: 1.5px; text-transform: uppercase; color: #94a3b8; }
.result-pct    { font-size: 3.5rem; font-weight: 700; line-height: 1.1; margin: 0.3rem 0; }
.result-badge  { display: inline-block; font-size: 0.85rem; font-weight: 600; border-radius: 999px; padding: 0.25rem 0.9rem; margin-top: 0.5rem; }
.badge-high    { background: rgba(239,68,68,0.25);  color: #fca5a5; }
.badge-medium  { background: rgba(234,179,8,0.25);  color: #fde68a; }
.badge-low     { background: rgba(34,197,94,0.25);  color: #86efac; }

/* ── Action items ── */
.action-item {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    padding: 0.55rem 0.75rem;
    background: rgba(255,255,255,0.04);
    border-radius: 8px;
    margin-bottom: 0.4rem;
    font-size: 0.88rem;
    color: #cbd5e1;
    border-left: 3px solid #38bdf8;
}

/* ── Divider ── */
.divider { border: none; border-top: 1px solid #334155; margin: 1rem 0; }

/* ── Metric override ── */
[data-testid="metric-container"] {
    background: #0f172a;
    border: 1px solid #334155;
    border-radius: 10px;
    padding: 0.8rem 1rem;
}
[data-testid="metric-container"] label { color: #94a3b8 !important; }
[data-testid="metric-container"] [data-testid="metric-value"] { color: #f8fafc !important; }
</style>
""", unsafe_allow_html=True)


# ── Header ──────────────────────────────────────────────────────────────────
st.markdown('<p class="hero-title">📊 Customer Churn Predictor</p>', unsafe_allow_html=True)
st.markdown('<p class="hero-subtitle">Fill in the customer profile below to assess churn risk and get retention recommendations.</p>', unsafe_allow_html=True)

# ── Layout: two columns (inputs | results) ───────────────────────────────────
col_left, col_right = st.columns([3, 2], gap="large")

with col_left:

    # ── Section 1: Demographics ──────────────────────────────────────────────
    st.markdown('<div class="section-card"><div class="section-title">👤 Demographics</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1: gender     = st.selectbox("Gender",         ["Female", "Male"])
    with c2: senior     = st.selectbox("Senior Citizen", ["No", "Yes"])
    with c3: partner    = st.selectbox("Partner",        ["No", "Yes"])
    with c4: dependents = st.selectbox("Dependents",     ["No", "Yes"])
    st.markdown('</div>', unsafe_allow_html=True)

    # ── Section 2: Account & Tenure ──────────────────────────────────────────
    st.markdown('<div class="section-card"><div class="section-title">📋 Account Details</div>', unsafe_allow_html=True)
    tenure = st.slider("Tenure (Months)", 0, 72, 12)
    c5, c6, c7 = st.columns(3)
    with c5: contract  = st.selectbox("Contract Type",    ["Month-to-month", "One year", "Two year"])
    with c6: paperless = st.selectbox("Paperless Billing", ["No", "Yes"])
    with c7: payment   = st.selectbox("Payment Method",   ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
    st.markdown('</div>', unsafe_allow_html=True)

    # ── Section 3: Services ──────────────────────────────────────────────────
    st.markdown('<div class="section-card"><div class="section-title">📡 Services Subscribed</div>', unsafe_allow_html=True)
    s1, s2, s3 = st.columns(3)
    with s1:
        phone    = st.selectbox("Phone Service",  ["No", "Yes"])
        multiple = st.selectbox("Multiple Lines", ["No", "Yes"])
    with s2:
        internet   = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        security   = st.selectbox("Online Security",  ["No", "Yes"])
    with s3:
        backup     = st.selectbox("Online Backup",      ["No", "Yes"])
        protection = st.selectbox("Device Protection",  ["No", "Yes"])

    s4, s5, s6 = st.columns(3)
    with s4: support = st.selectbox("Tech Support",      ["No", "Yes"])
    with s5: tv      = st.selectbox("Streaming TV",      ["No", "Yes"])
    with s6: movies  = st.selectbox("Streaming Movies",  ["No", "Yes"])
    st.markdown('</div>', unsafe_allow_html=True)

    # ── Section 4: Billing ───────────────────────────────────────────────────
    st.markdown('<div class="section-card"><div class="section-title">💳 Billing</div>', unsafe_allow_html=True)
    b1, b2 = st.columns(2)
    with b1: monthly = st.number_input("Monthly Charges ($)", min_value=0.0, value=70.0, step=1.0)
    with b2: total   = st.number_input("Total Charges ($)",   min_value=0.0, value=1000.0, step=10.0)
    st.markdown('</div>', unsafe_allow_html=True)

    predict_btn = st.button("🔍  Predict Churn Risk")


# ── Encoding (identical logic) ────────────────────────────────────────────────
gender_enc     = 1 if gender     == "Male" else 0
senior_enc     = 1 if senior     == "Yes"  else 0
partner_enc    = 1 if partner    == "Yes"  else 0
dependents_enc = 1 if dependents == "Yes"  else 0
phone_enc      = 1 if phone      == "Yes"  else 0
multiple_enc   = 1 if multiple   == "Yes"  else 0
internet_enc   = {"DSL": 0, "Fiber optic": 1, "No": 2}[internet]
security_enc   = 1 if security   == "Yes"  else 0
backup_enc     = 1 if backup     == "Yes"  else 0
protection_enc = 1 if protection == "Yes"  else 0
support_enc    = 1 if support    == "Yes"  else 0
tv_enc         = 1 if tv         == "Yes"  else 0
movies_enc     = 1 if movies     == "Yes"  else 0
contract_enc   = {"Month-to-month": 0, "One year": 1, "Two year": 2}[contract]
paperless_enc  = 1 if paperless  == "Yes"  else 0
payment_enc    = {"Electronic check": 0, "Mailed check": 1, "Bank transfer (automatic)": 2, "Credit card (automatic)": 3}[payment]


# ── Right column: result panel ────────────────────────────────────────────────
with col_right:
    st.markdown("#### Prediction Result")

    if predict_btn:
        customer_data = np.array([[
            gender_enc, senior_enc, partner_enc, dependents_enc, tenure,
            phone_enc, multiple_enc, internet_enc,
            security_enc, backup_enc, protection_enc, support_enc,
            tv_enc, movies_enc,
            contract_enc, paperless_enc, payment_enc,
            monthly, total
        ]])

        customer_data_scaled = scaler.transform(customer_data)
        prediction           = model.predict(customer_data_scaled)
        probability          = model.predict_proba(customer_data_scaled)
        churn_probability    = probability[0][1] * 100

        # ── Risk level ───────────────────────────────────────────────────────
        if churn_probability >= 70:
            risk_class  = "high"
            badge_class = "badge-high"
            badge_label = "🔴 High Risk"
            pct_color   = "#f87171"
            actions = [
                "Offer a loyalty discount",
                "Promote an annual contract",
                "Assign a customer success executive",
                "Provide premium technical support",
            ]
        elif churn_probability >= 30:
            risk_class  = "medium"
            badge_class = "badge-medium"
            badge_label = "🟡 Medium Risk"
            pct_color   = "#fbbf24"
            actions = [
                "Send targeted promotional offers",
                "Encourage service upgrades",
                "Improve ongoing customer engagement",
            ]
        else:
            risk_class  = "low"
            badge_class = "badge-low"
            badge_label = "🟢 Low Risk"
            pct_color   = "#4ade80"
            actions = [
                "Continue standard customer service",
            ]

        # ── Result card ───────────────────────────────────────────────────────
        outcome = "Likely to Churn" if prediction[0] == 1 else "Likely to Stay"
        st.markdown(f"""
        <div class="result-card {risk_class}">
            <div class="result-label">Churn Probability</div>
            <div class="result-pct" style="color:{pct_color}">{churn_probability:.1f}%</div>
            <span class="result-badge {badge_class}">{badge_label}</span>
            <hr class="divider">
            <div style="font-size:0.9rem; color:#94a3b8; margin-top:0.2rem;">
                Prediction: <strong style="color:#f1f5f9">{outcome}</strong>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Gauge-style progress bar ──────────────────────────────────────────
        st.markdown("<br>", unsafe_allow_html=True)
        st.progress(int(churn_probability))

        # ── Retention actions ─────────────────────────────────────────────────
        st.markdown("#### 🎯 Recommended Actions")
        for action in actions:
            st.markdown(f'<div class="action-item">✓ {action}</div>', unsafe_allow_html=True)

        # ── Quick metrics ─────────────────────────────────────────────────────
        st.markdown("<br>", unsafe_allow_html=True)
        m1, m2 = st.columns(2)
        m1.metric("Monthly Charges", f"${monthly:.0f}")
        m2.metric("Tenure",          f"{tenure} mo")

    else:
        # placeholder state
        st.markdown("""
        <div style="
            background:#1e293b;
            border:1px dashed #334155;
            border-radius:14px;
            padding:3rem 2rem;
            text-align:center;
            color:#475569;">
            <div style="font-size:2.5rem;margin-bottom:0.75rem;">🔍</div>
            <div style="font-size:1rem;font-weight:600;color:#64748b;">No prediction yet</div>
            <div style="font-size:0.85rem;margin-top:0.4rem;">
                Complete the form and click <strong style="color:#38bdf8">Predict Churn Risk</strong>
            </div>
        </div>
        """, unsafe_allow_html=True)
