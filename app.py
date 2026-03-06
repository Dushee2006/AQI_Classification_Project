import streamlit as st
import numpy as np
import pickle

st.set_page_config(
    page_title="Air Quality Classifier",
    page_icon="🌿",
    layout="centered"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.aqi-card { border-radius: 16px; padding: 2rem; text-align: center; margin: 1.5rem 0; }
.aqi-label { font-family: 'Space Mono', monospace; font-size: 1.8rem; font-weight: 700; }
.aqi-sub { font-size: 0.9rem; margin-top: 0.4rem; opacity: 0.85; }
.info-box { background: #161b22; border: 1px solid #30363d; border-radius: 12px;
            padding: 1rem 1.4rem; margin-top: 1rem; font-size: 0.88rem; color: #8b949e; }
footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    with open("model_rf.pkl", "rb") as f:
        model = pickle.load(f)
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open("label_encoder.pkl", "rb") as f:
        le = pickle.load(f)
    return model, scaler, le

model, scaler, le = load_models()

AQI_STYLES = {
    "Good":                            {"bg": "#0d3b1e", "color": "#3fb950", "emoji": "✅"},
    "Moderate":                        {"bg": "#3b2e00", "color": "#d29922", "emoji": "🟡"},
    "Unhealthy for Sensitive Groups":  {"bg": "#3b1f00", "color": "#f0883e", "emoji": "🟠"},
    "Unhealthy":                       {"bg": "#3b0d0d", "color": "#f85149", "emoji": "🔴"},
    "Very Unhealthy":                  {"bg": "#2e0a3b", "color": "#bc8cff", "emoji": "🟣"},
    "Hazardous":                       {"bg": "#2d0f0f", "color": "#ff7b72", "emoji": "☠️"},
}

AQI_ADVICE = {
    "Good":                            "Air quality is satisfactory. Enjoy outdoor activities freely.",
    "Moderate":                        "Acceptable air quality. Sensitive people should limit outdoor exertion.",
    "Unhealthy for Sensitive Groups":  "Sensitive groups may experience health effects.",
    "Unhealthy":                       "Everyone may experience health effects. Limit outdoor exertion.",
    "Very Unhealthy":                  "Health alert: avoid outdoor activities.",
    "Hazardous":                       "Emergency conditions. Everyone is affected. Stay indoors.",
}

st.markdown("""
<div style="text-align:center; padding: 2rem 0 1rem 0;">
    <h1 style="font-family:'Space Mono',monospace; font-size:2rem;">🌿 Air Quality Classifier</h1>
    <p style="color:#8b949e;">Enter pollutant levels to predict the AQI category</p>
</div>
""", unsafe_allow_html=True)

st.divider()
st.markdown("#### 🎛️ Pollutant Input Values")

col1, col2 = st.columns(2)
with col1:
    co    = st.slider("🟤 CO AQI Value",    0, 133, 1)
    ozone = st.slider("🔵 Ozone AQI Value", 0, 235, 35)
with col2:
    no2  = st.slider("🟠 NO2 AQI Value",    0, 91,  2)
    pm25 = st.slider("🔴 PM2.5 AQI Value",  0, 500, 55)

st.divider()

input_data   = np.array([[co, ozone, no2, pm25]])
input_scaled = scaler.transform(input_data)
pred_encoded = model.predict(input_scaled)[0]
pred_proba   = model.predict_proba(input_scaled)[0]
pred_label   = le.inverse_transform([pred_encoded])[0]

style  = AQI_STYLES.get(pred_label, {"bg": "#161b22", "color": "#e6edf3", "emoji": "❓"})
advice = AQI_ADVICE.get(pred_label, "")

st.markdown(f"""
<div class="aqi-card" style="background:{style['bg']}; border: 1.5px solid {style['color']};">
    <div style="font-size:2.5rem">{style['emoji']}</div>
    <div class="aqi-label" style="color:{style['color']}">{pred_label}</div>
    <div class="aqi-sub" style="color:{style['color']}">{advice}</div>
</div>
""", unsafe_allow_html=True)

with st.expander("📊 Prediction Confidence"):
    proba_df = dict(zip(le.classes_, pred_proba))
    proba_sorted = dict(sorted(proba_df.items(), key=lambda x: x[1], reverse=True))
    for label, prob in proba_sorted.items():
        s = AQI_STYLES.get(label, {"color": "#8b949e"})
        st.markdown(f"""
        <div style="display:flex; justify-content:space-between; padding:4px 0; font-size:0.88rem;">
            <span style="color:{s['color']}">{label}</span>
            <span style="color:#8b949e">{prob*100:.1f}%</span>
        </div>""", unsafe_allow_html=True)
        st.progress(float(prob))

st.markdown("""
<div class="info-box">
    <strong style="color:#e6edf3">About this model</strong><br>
    Trained on 23,463 global air quality records across 175 countries.
    Uses Random Forest with CO, Ozone, NO2, and PM2.5 AQI values.
</div>
""", unsafe_allow_html=True)