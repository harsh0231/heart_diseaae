import streamlit as st
import numpy as np
import joblib

# Page config
st.set_page_config(
    page_title="Heart Disease Predictor",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS - Professional Light Theme with Animations
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');

    * { font-family: 'Plus Jakarta Sans', sans-serif; }

    /* ── Animations ── */
    @keyframes fadeInUp {
        from { opacity: 0; transform: translateY(30px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @keyframes fadeIn {
        from { opacity: 0; }
        to { opacity: 1; }
    }
    @keyframes slideInLeft {
        from { opacity: 0; transform: translateX(-40px); }
        to { opacity: 1; transform: translateX(0); }
    }
    @keyframes slideInRight {
        from { opacity: 0; transform: translateX(40px); }
        to { opacity: 1; transform: translateX(0); }
    }
    @keyframes pulse {
        0%, 100% { transform: scale(1); }
        50% { transform: scale(1.05); }
    }
    @keyframes heartbeat {
        0%, 100% { transform: scale(1); }
        15% { transform: scale(1.15); }
        30% { transform: scale(1); }
        45% { transform: scale(1.1); }
    }
    @keyframes shimmer {
        0% { background-position: -200% center; }
        100% { background-position: 200% center; }
    }
    @keyframes barGrow {
        from { width: 0% !important; }
    }
    @keyframes countUp {
        from { opacity: 0; transform: scale(0.5); }
        to { opacity: 1; transform: scale(1); }
    }
    @keyframes borderGlow {
        0%, 100% { box-shadow: 0 0 15px rgba(239,68,68,0.1); }
        50% { box-shadow: 0 0 25px rgba(239,68,68,0.2); }
    }
    @keyframes borderGlowGreen {
        0%, 100% { box-shadow: 0 0 15px rgba(34,197,94,0.1); }
        50% { box-shadow: 0 0 25px rgba(34,197,94,0.2); }
    }
    @keyframes float {
        0%, 100% { transform: translateY(0px); }
        50% { transform: translateY(-8px); }
    }

    /* ── Background ── */
    .stApp {
        background: #f8f9fb;
    }

    /* ── Header Banner ── */
    .header-banner {
        background: linear-gradient(135deg, #ffffff, #f8fafc);
        border: 1px solid #e2e8f0;
        border-radius: 24px;
        padding: 40px 30px 35px;
        margin-bottom: 30px;
        text-align: center;
        position: relative;
        overflow: hidden;
        box-shadow: 0 4px 20px rgba(0,0,0,0.04);
        animation: fadeInUp 0.8s ease-out;
    }
    .header-banner::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 4px;
        background: linear-gradient(90deg, #ef4444, #f97316, #ef4444, #ec4899);
        background-size: 200% auto;
        animation: shimmer 3s linear infinite;
    }
    .header-icon {
        font-size: 3rem;
        margin-bottom: 8px;
        animation: heartbeat 1.5s ease-in-out infinite;
        display: inline-block;
    }
    .header-title {
        font-size: 2.5rem;
        font-weight: 800;
        color: #1e293b;
        margin: 0;
        letter-spacing: -1px;
        line-height: 1.2;
    }
    .header-title span {
        background: linear-gradient(135deg, #ef4444, #dc2626);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .header-desc {
        font-size: 1.05rem;
        color: #64748b;
        margin-top: 8px;
        font-weight: 400;
    }
    .header-badges {
        display: flex;
        justify-content: center;
        gap: 10px;
        margin-top: 18px;
        flex-wrap: wrap;
    }
    .badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: #f1f5f9;
        border: 1px solid #e2e8f0;
        border-radius: 50px;
        padding: 6px 16px;
        font-size: 0.78rem;
        font-weight: 500;
        color: #475569;
        transition: all 0.3s ease;
    }
    .badge:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0,0,0,0.06);
    }
    .badge-dot {
        width: 7px; height: 7px;
        border-radius: 50%;
        display: inline-block;
    }

    /* ── Cards ── */
    .glass-card {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 20px;
        padding: 28px;
        margin-bottom: 22px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04), 0 4px 16px rgba(0,0,0,0.03);
        transition: all 0.3s ease;
        animation: slideInLeft 0.6s ease-out both;
    }
    .glass-card:hover {
        box-shadow: 0 4px 20px rgba(0,0,0,0.07);
        transform: translateY(-2px);
    }
    .card-1 { animation-delay: 0.1s; }
    .card-2 { animation-delay: 0.2s; }
    .card-3 { animation-delay: 0.3s; }

    .card-title {
        font-size: 0.85rem;
        font-weight: 700;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 2px;
        margin-bottom: 18px;
        padding-bottom: 12px;
        border-bottom: 2px solid #f1f5f9;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .card-title-icon {
        width: 32px; height: 32px;
        border-radius: 10px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 0.95rem;
    }

    /* ── Result Cards ── */
    .result-positive {
        background: linear-gradient(145deg, #fff5f5, #fee2e2, #fef2f2);
        border: 1.5px solid #fca5a5;
        border-radius: 24px;
        padding: 40px 30px;
        text-align: center;
        animation: fadeInUp 0.6s ease-out, borderGlow 2s ease-in-out infinite;
    }
    .result-negative {
        background: linear-gradient(145deg, #f0fdf4, #dcfce7, #f0fdf9);
        border: 1.5px solid #86efac;
        border-radius: 24px;
        padding: 40px 30px;
        text-align: center;
        animation: fadeInUp 0.6s ease-out, borderGlowGreen 2s ease-in-out infinite;
    }
    .result-icon {
        font-size: 3.5rem;
        margin-bottom: 12px;
        animation: pulse 2s ease-in-out infinite;
        display: inline-block;
    }
    .result-title {
        font-size: 1.7rem;
        font-weight: 800;
        margin-bottom: 6px;
        letter-spacing: -0.5px;
    }
    .result-subtitle {
        font-size: 0.95rem;
        font-weight: 400;
        color: #6b7280;
        margin-bottom: 5px;
    }

    /* ── Confidence Bar ── */
    .conf-bar-bg {
        background: #e5e7eb;
        border-radius: 14px;
        height: 16px;
        margin-top: 18px;
        overflow: hidden;
        box-shadow: inset 0 1px 3px rgba(0,0,0,0.08);
    }
    .conf-bar-fill-red {
        height: 100%;
        border-radius: 14px;
        background: linear-gradient(90deg, #fca5a5, #ef4444, #dc2626);
        animation: barGrow 1.2s ease-out;
        box-shadow: 0 0 10px rgba(239,68,68,0.3);
    }
    .conf-bar-fill-green {
        height: 100%;
        border-radius: 14px;
        background: linear-gradient(90deg, #86efac, #22c55e, #16a34a);
        animation: barGrow 1.2s ease-out;
        box-shadow: 0 0 10px rgba(34,197,94,0.3);
    }
    .conf-text {
        text-align: center;
        font-size: 2.4rem;
        font-weight: 800;
        margin-top: 12px;
        letter-spacing: -1px;
        animation: countUp 0.8s ease-out 0.4s both;
    }

    /* ── Metric Boxes ── */
    .metric-row {
        display: flex;
        gap: 12px;
        margin-top: 15px;
    }
    .metric-box {
        flex: 1;
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 16px 12px;
        text-align: center;
        transition: all 0.3s ease;
    }
    .metric-box:hover {
        transform: translateY(-3px);
        box-shadow: 0 6px 16px rgba(0,0,0,0.06);
    }
    .metric-value {
        font-size: 1.3rem;
        font-weight: 800;
        color: #1e293b;
    }
    .metric-label {
        font-size: 0.7rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        margin-top: 4px;
        font-weight: 600;
    }

    /* ── Breakdown Metric (result page) ── */
    .breakdown-box {
        background: #ffffff;
        border: 1.5px solid #e5e7eb;
        border-radius: 16px;
        padding: 20px;
        text-align: center;
        transition: all 0.3s ease;
        animation: fadeIn 0.6s ease-out 0.8s both;
    }
    .breakdown-box:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 20px rgba(0,0,0,0.06);
    }

    /* ── Summary Rows ── */
    .summary-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 11px 16px;
        border-radius: 10px;
        margin-bottom: 4px;
        transition: background 0.2s ease;
        animation: fadeIn 0.4s ease-out both;
    }
    .summary-row:nth-child(odd) { background: #f8fafc; }
    .summary-row:hover { background: #f1f5f9; }
    .summary-label {
        color: #64748b;
        font-weight: 500;
        font-size: 0.9rem;
    }
    .summary-value {
        color: #1e293b;
        font-weight: 700;
        font-size: 0.9rem;
    }

    /* ── Sidebar ── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #ffffff 0%, #f8fafc 100%);
        border-right: 1px solid #e5e7eb;
    }
    section[data-testid="stSidebar"] .stMarkdown p {
        color: #4b5563;
    }
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: #1e293b;
        font-weight: 700;
    }
    .sidebar-logo {
        text-align: center;
        padding: 10px 0 5px;
        animation: fadeIn 0.8s ease-out;
    }
    .sidebar-logo-icon {
        font-size: 2.5rem;
        animation: heartbeat 2s ease-in-out infinite;
        display: inline-block;
    }
    .sidebar-logo-text {
        font-size: 1.1rem;
        font-weight: 700;
        color: #1e293b;
        margin-top: 4px;
    }
    .sidebar-divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, #e2e8f0, transparent);
        margin: 18px 0;
    }
    .sidebar-section-title {
        font-size: 0.72rem;
        font-weight: 700;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 2px;
        margin-bottom: 12px;
    }
    .sidebar-about {
        font-size: 0.88rem;
        color: #64748b;
        line-height: 1.65;
    }
    .sidebar-tech {
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
        margin-top: 10px;
    }
    .sidebar-tech-tag {
        background: #f1f5f9;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 4px 10px;
        font-size: 0.72rem;
        font-weight: 600;
        color: #475569;
    }

    /* ── Button ── */
    .stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #ef4444, #dc2626) !important;
        color: white !important;
        border: none !important;
        border-radius: 14px !important;
        padding: 16px 30px !important;
        font-size: 1.05rem !important;
        font-weight: 700 !important;
        letter-spacing: 0.5px;
        transition: all 0.35s cubic-bezier(0.4, 0, 0.2, 1) !important;
        box-shadow: 0 4px 14px rgba(239,68,68,0.3) !important;
        text-transform: uppercase;
    }
    .stButton > button:hover {
        transform: translateY(-3px) !important;
        box-shadow: 0 8px 25px rgba(239,68,68,0.4) !important;
    }
    .stButton > button:active {
        transform: translateY(-1px) !important;
    }

    /* ── Inputs ── */
    .stSelectbox label, .stSlider label, .stNumberInput label {
        color: #374151 !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
    }

    /* ── Info Box ── */
    .info-box {
        background: linear-gradient(135deg, #eff6ff, #e0f2fe);
        border-left: 3px solid #3b82f6;
        border-radius: 0 10px 10px 0;
        padding: 9px 14px;
        margin: 6px 0 0;
        font-size: 0.78rem;
        color: #1e40af;
        font-weight: 500;
    }

    /* ── Waiting Card ── */
    .waiting-card {
        background: #ffffff;
        border: 2px dashed #d1d5db;
        border-radius: 24px;
        padding: 60px 30px;
        text-align: center;
        animation: fadeInUp 0.6s ease-out;
        transition: all 0.3s ease;
    }
    .waiting-card:hover { border-color: #9ca3af; }
    .waiting-icon {
        font-size: 4rem;
        animation: float 3s ease-in-out infinite;
        display: inline-block;
        margin-bottom: 15px;
    }
    .waiting-title {
        font-size: 1.25rem;
        font-weight: 700;
        color: #374151;
        margin-bottom: 8px;
    }
    .waiting-desc {
        font-size: 0.95rem;
        color: #6b7280;
        line-height: 1.6;
    }
    .waiting-steps {
        display: flex;
        justify-content: center;
        gap: 30px;
        margin-top: 25px;
    }
    .waiting-step {
        text-align: center;
        animation: fadeInUp 0.6s ease-out both;
    }
    .waiting-step:nth-child(1) { animation-delay: 0.2s; }
    .waiting-step:nth-child(2) { animation-delay: 0.4s; }
    .waiting-step:nth-child(3) { animation-delay: 0.6s; }
    .step-num {
        width: 36px; height: 36px;
        border-radius: 50%;
        background: linear-gradient(135deg, #fee2e2, #fecaca);
        color: #dc2626;
        font-weight: 800;
        font-size: 0.9rem;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        margin-bottom: 8px;
    }
    .step-text {
        font-size: 0.78rem;
        color: #6b7280;
        font-weight: 500;
    }

    /* ── Footer ── */
    .footer {
        text-align: center;
        color: #9ca3af;
        font-size: 0.78rem;
        margin-top: 40px;
        padding: 20px;
        border-top: 1px solid #f1f5f9;
        animation: fadeIn 0.8s ease-out;
    }
    .footer a { color: #ef4444; text-decoration: none; font-weight: 600; }

    /* ── Hide Streamlit Defaults ── */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# Load model and scaler
@st.cache_resource
def load_artifacts():
    model = joblib.load('heart_disease_model.pkl')
    scaler = joblib.load('scaler.pkl')
    return model, scaler

model, scaler = load_artifacts()

# ── Header Banner ──
st.markdown("""
<div class="header-banner">
    <div class="header-icon">&#10084;&#65039;</div>
    <h1 class="header-title">Heart Disease <span>Predictor</span></h1>
    <p class="header-desc">AI-powered cardiac risk assessment using clinical data & machine learning</p>
    <div class="header-badges">
        <div class="badge"><span class="badge-dot" style="background:#22c55e;"></span> ML Powered</div>
        <div class="badge"><span class="badge-dot" style="background:#3b82f6;"></span> 80.3% Accuracy</div>
        <div class="badge"><span class="badge-dot" style="background:#f59e0b;"></span> Real-time Prediction</div>
        <div class="badge"><span class="badge-dot" style="background:#8b5cf6;"></span> 13 Clinical Features</div>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ──
with st.sidebar:
    st.markdown("""
    <div class="sidebar-logo">
        <div class="sidebar-logo-icon">&#10084;&#65039;</div>
        <div class="sidebar-logo-text">CardioPredict</div>
    </div>
    <div class="sidebar-divider"></div>
    <div class="sidebar-section-title">About This App</div>
    <div class="sidebar-about">
        Predicts heart disease risk using a <b>Logistic Regression</b> model trained on
        clinical patient data from the UCI Heart Disease dataset.
    </div>
    <div class="sidebar-divider"></div>
    <div class="sidebar-section-title">Model Metrics</div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="metric-row">
        <div class="metric-box">
            <div class="metric-value" style="color:#16a34a;">80.3%</div>
            <div class="metric-label">Accuracy</div>
        </div>
        <div class="metric-box">
            <div class="metric-value" style="color:#2563eb;">87.1%</div>
            <div class="metric-label">ROC-AUC</div>
        </div>
    </div>
    <div class="metric-row">
        <div class="metric-box">
            <div class="metric-value" style="color:#d97706;">80.0%</div>
            <div class="metric-label">Precision</div>
        </div>
        <div class="metric-box">
            <div class="metric-value" style="color:#7c3aed;">84.8%</div>
            <div class="metric-label">Recall</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="sidebar-divider"></div>
    <div class="sidebar-section-title">Tech Stack</div>
    <div class="sidebar-tech">
        <span class="sidebar-tech-tag">Python</span>
        <span class="sidebar-tech-tag">Scikit-learn</span>
        <span class="sidebar-tech-tag">Streamlit</span>
        <span class="sidebar-tech-tag">Pandas</span>
        <span class="sidebar-tech-tag">NumPy</span>
    </div>
    <div class="sidebar-divider"></div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<p style="color:#9ca3af;font-size:0.75rem;line-height:1.5;">'
        '&#9888; <b>Disclaimer:</b> This tool is for educational purposes only '
        'and should not replace professional medical advice or diagnosis.</p>',
        unsafe_allow_html=True
    )

# ── Main Content ──
col_left, col_right = st.columns([3, 2], gap="large")

with col_left:
    # Card 1: Patient Info
    st.markdown(
        '<div class="glass-card card-1">'
        '<div class="card-title">'
        '<span class="card-title-icon" style="background:#eff6ff;color:#3b82f6;">&#128100;</span>'
        ' Patient Information</div>',
        unsafe_allow_html=True
    )

    r1c1, r1c2, r1c3 = st.columns(3)
    with r1c1:
        age = st.slider("Age", 20, 100, 50)
    with r1c2:
        sex = st.selectbox("Sex", ["Male", "Female"])
    with r1c3:
        cp = st.selectbox("Chest Pain Type", [
            "Typical Angina",
            "Atypical Angina",
            "Non-anginal Pain",
            "Asymptomatic"
        ])

    st.markdown('</div>', unsafe_allow_html=True)

    # Card 2: Clinical Measurements
    st.markdown(
        '<div class="glass-card card-2">'
        '<div class="card-title">'
        '<span class="card-title-icon" style="background:#fef3c7;color:#d97706;">&#129657;</span>'
        ' Clinical Measurements</div>',
        unsafe_allow_html=True
    )

    r2c1, r2c2 = st.columns(2)
    with r2c1:
        trestbps = st.slider("Resting Blood Pressure (mm Hg)", 80, 220, 120)
        st.markdown('<div class="info-box">&#128313; Normal: 90-120 mm Hg</div>', unsafe_allow_html=True)
    with r2c2:
        chol = st.slider("Cholesterol (mg/dl)", 100, 600, 200)
        st.markdown('<div class="info-box">&#128313; Normal: &lt; 200 mg/dl</div>', unsafe_allow_html=True)

    r3c1, r3c2 = st.columns(2)
    with r3c1:
        thalach = st.slider("Max Heart Rate Achieved", 60, 220, 150)
        st.markdown('<div class="info-box">&#128313; Normal max: 220 - age</div>', unsafe_allow_html=True)
    with r3c2:
        oldpeak = st.slider("ST Depression (Oldpeak)", 0.0, 7.0, 1.0, step=0.1)
        st.markdown('<div class="info-box">&#128313; Normal: 0 - 1.0</div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

    # Card 3: Additional Tests
    st.markdown(
        '<div class="glass-card card-3">'
        '<div class="card-title">'
        '<span class="card-title-icon" style="background:#f0fdf4;color:#16a34a;">&#128300;</span>'
        ' Additional Tests</div>',
        unsafe_allow_html=True
    )

    r4c1, r4c2, r4c3 = st.columns(3)
    with r4c1:
        fbs = st.selectbox("Fasting Blood Sugar > 120", ["No", "Yes"])
    with r4c2:
        restecg = st.selectbox("Resting ECG", [
            "Normal",
            "ST-T Abnormality",
            "LV Hypertrophy"
        ])
    with r4c3:
        exang = st.selectbox("Exercise Induced Angina", ["No", "Yes"])

    r5c1, r5c2, r5c3 = st.columns(3)
    with r5c1:
        slope = st.selectbox("ST Slope", [
            "Downsloping",
            "Flat",
            "Upsloping"
        ])
    with r5c2:
        ca = st.selectbox("Major Vessels (0-3)", [0, 1, 2, 3])
    with r5c3:
        thal = st.selectbox("Thalassemia", [
            "Normal",
            "Fixed Defect",
            "Reversible Defect",
            "Other"
        ])

    st.markdown('</div>', unsafe_allow_html=True)

    predict_btn = st.button("&#9829;  ANALYZE HEART DISEASE RISK")

# Encode inputs
sex_val = 1 if sex == "Male" else 0
cp_val = ["Typical Angina", "Atypical Angina", "Non-anginal Pain", "Asymptomatic"].index(cp)
fbs_val = 1 if fbs == "Yes" else 0
restecg_val = ["Normal", "ST-T Abnormality", "LV Hypertrophy"].index(restecg)
exang_val = 1 if exang == "Yes" else 0
slope_val = ["Downsloping", "Flat", "Upsloping"].index(slope)
thal_map = {"Normal": 1, "Fixed Defect": 2, "Reversible Defect": 3, "Other": 0}
thal_val = thal_map[thal]

features = np.array([[age, sex_val, cp_val, trestbps, chol, fbs_val,
                       restecg_val, thalach, exang_val, oldpeak, slope_val,
                       ca, thal_val]])

# ── Results Column ──
with col_right:
    if predict_btn:
        features_scaled = scaler.transform(features)
        prediction = model.predict(features_scaled)[0]
        probability = model.predict_proba(features_scaled)[0]

        risk_pct = probability[1] * 100
        safe_pct = probability[0] * 100

        if prediction == 1:
            st.markdown(f"""
            <div class="result-positive">
                <div class="result-icon">&#9888;&#65039;</div>
                <div class="result-title" style="color:#dc2626;">High Risk Detected</div>
                <div class="result-subtitle">The model indicates a likelihood of heart disease</div>
                <div class="conf-bar-bg"><div class="conf-bar-fill-red" style="width:{risk_pct}%"></div></div>
                <div class="conf-text" style="color:#dc2626;">{risk_pct:.1f}%</div>
                <div class="result-subtitle">Risk Probability</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-negative">
                <div class="result-icon">&#9989;</div>
                <div class="result-title" style="color:#16a34a;">Low Risk</div>
                <div class="result-subtitle">The model indicates a low likelihood of heart disease</div>
                <div class="conf-bar-bg"><div class="conf-bar-fill-green" style="width:{safe_pct}%"></div></div>
                <div class="conf-text" style="color:#16a34a;">{safe_pct:.1f}%</div>
                <div class="result-subtitle">Healthy Probability</div>
            </div>
            """, unsafe_allow_html=True)

        # Probability Breakdown
        st.markdown('<div style="height:20px;"></div>', unsafe_allow_html=True)
        b1, b2 = st.columns(2)
        with b1:
            st.markdown(f"""
            <div class="breakdown-box" style="border-color:#86efac;">
                <div style="font-size:0.7rem;font-weight:700;color:#94a3b8;text-transform:uppercase;letter-spacing:1.5px;margin-bottom:6px;">No Disease</div>
                <div style="font-size:1.8rem;font-weight:800;color:#16a34a;">{safe_pct:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)
        with b2:
            st.markdown(f"""
            <div class="breakdown-box" style="border-color:#fca5a5;">
                <div style="font-size:0.7rem;font-weight:700;color:#94a3b8;text-transform:uppercase;letter-spacing:1.5px;margin-bottom:6px;">Heart Disease</div>
                <div style="font-size:1.8rem;font-weight:800;color:#dc2626;">{risk_pct:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)

        # Input Summary
        st.markdown(
            '<div style="height:20px;"></div>'
            '<div class="glass-card" style="animation:slideInRight 0.6s ease-out 0.6s both;">'
            '<div class="card-title">'
            '<span class="card-title-icon" style="background:#f5f3ff;color:#7c3aed;">&#128203;</span>'
            ' Input Summary</div>',
            unsafe_allow_html=True
        )

        summary_data = {
            "&#128100; Age": f"{age} years",
            "&#9892; Sex": sex,
            "&#128148; Chest Pain": cp,
            "&#128200; Blood Pressure": f"{trestbps} mm Hg",
            "&#129656; Cholesterol": f"{chol} mg/dl",
            "&#128147; Max Heart Rate": str(thalach),
            "&#128201; ST Depression": str(oldpeak),
            "&#129657; Major Vessels": str(ca),
        }
        for k, v in summary_data.items():
            st.markdown(
                f'<div class="summary-row">'
                f'<span class="summary-label">{k}</span>'
                f'<span class="summary-value">{v}</span></div>',
                unsafe_allow_html=True
            )

        st.markdown('</div>', unsafe_allow_html=True)

    else:
        st.markdown("""
        <div class="waiting-card">
            <div class="waiting-icon">&#128147;</div>
            <div class="waiting-title">Ready for Analysis</div>
            <div class="waiting-desc">
                Fill in the patient's clinical data on the left panel<br>and click <b style="color:#dc2626;">Analyze</b> to get the prediction.
            </div>
            <div class="waiting-steps">
                <div class="waiting-step">
                    <div class="step-num">1</div>
                    <div class="step-text">Enter<br>Patient Data</div>
                </div>
                <div class="waiting-step">
                    <div class="step-num">2</div>
                    <div class="step-text">Click<br>Analyze</div>
                </div>
                <div class="waiting-step">
                    <div class="step-num">3</div>
                    <div class="step-text">View<br>Results</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

# Footer
st.markdown(
    '<div class="footer">'
    'Built with <span style="color:#ef4444;">&#9829;</span> using '
    '<b>Streamlit</b> & <b>Scikit-learn</b> | Heart Disease Prediction System'
    '</div>',
    unsafe_allow_html=True
)
