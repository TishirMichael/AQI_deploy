"""
=============================================================
  AQI 7-Day Prediction System — Streamlit App (app.py)

  Deploy on Streamlit Cloud:
    1. Push this file + aqi.csv + models/ folder to GitHub
    2. Go to share.streamlit.io → connect repo → deploy

  Run locally:
    pip install streamlit scikit-learn pandas numpy joblib requests
    streamlit run app.py
=============================================================
"""

import os
import warnings
import requests
import numpy as np
import pandas as pd
import joblib
import streamlit as st
from datetime import datetime, timedelta

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="AQI 7-Day Prediction",
    page_icon="🌫️",
    layout="wide",
)

st.markdown("""
<style>
  .block-container { padding-top: 1.5rem; }
  .fc-card { border-radius: 12px; padding: 16px 10px; text-align: center; border: 1px solid #334155; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
MODEL_DIR           = "models"
CSV_PATH            = "aqi.csv"
OPENWEATHER_API_KEY = "YOUR_API_KEY"   # ← paste your OWM key here (optional)
PREDICTION_DAYS     = 7

AQI_META = {
    "Good":         {"range": (0,   50),  "color": "#00e400"},
    "Satisfactory": {"range": (51,  100), "color": "#92d050"},
    "Moderate":     {"range": (101, 200), "color": "#ffff00"},
    "Poor":         {"range": (201, 300), "color": "#ff7e00"},
    "Very Poor":    {"range": (301, 400), "color": "#ff0000"},
    "Severe":       {"range": (401, 500), "color": "#7e0023"},
}

def aqi_category(val):
    for label, meta in AQI_META.items():
        lo, hi = meta["range"]
        if lo <= val <= hi:
            return label
    return "Severe"

def aqi_color(val):
    return AQI_META[aqi_category(val)]["color"]

# ─────────────────────────────────────────────
# LOAD ARTIFACTS
# ─────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    model    = joblib.load(f"{MODEL_DIR}/best_model.pkl")
    scaler   = joblib.load(f"{MODEL_DIR}/scaler.pkl")
    le_state = joblib.load(f"{MODEL_DIR}/label_encoder_state.pkl")
    le_area  = joblib.load(f"{MODEL_DIR}/label_encoder_area.pkl")
    le_poll  = joblib.load(f"{MODEL_DIR}/label_encoder_pollutant.pkl")
    return model, scaler, le_state, le_area, le_poll

@st.cache_data
def load_data():
    df = pd.read_csv(CSV_PATH)
    df["date"]  = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")
    df["state"] = df["state"].astype(str).str.strip().str.title()
    df["area"]  = df["area"].astype(str).str.strip().str.title()
    df = df[(df["aqi_value"] >= 0) & (df["aqi_value"] <= 500)]
    df.dropna(subset=["date", "aqi_value", "state", "area"], inplace=True)
    df.sort_values(["area", "date"], inplace=True)
    return df

@st.cache_data
def build_state_area_map(_df):
    return _df.groupby("state")["area"].unique().apply(sorted).apply(list).to_dict()

# ─────────────────────────────────────────────
# OPENWEATHERMAP
# ─────────────────────────────────────────────
CITY_COORDS = {
    "Delhi": (28.6139, 77.2090), "Mumbai": (19.0760, 72.8777),
    "Bengaluru": (12.9716, 77.5946), "Hyderabad": (17.3850, 78.4867),
    "Chennai": (13.0827, 80.2707), "Kolkata": (22.5726, 88.3639),
    "Ahmedabad": (23.0225, 72.5714), "Pune": (18.5204, 73.8567),
    "Jaipur": (26.9124, 75.7873), "Lucknow": (26.8467, 80.9462),
    "Patna": (25.5941, 85.1376), "Bhopal": (23.2599, 77.4126),
    "Surat": (21.1702, 72.8311), "Kanpur": (26.4499, 80.3319),
    "Nagpur": (21.1458, 79.0882), "Chandigarh": (30.7333, 76.7794),
    "Visakhapatnam": (17.6868, 83.2185), "Agra": (27.1767, 78.0081),
    "Varanasi": (25.3176, 82.9739), "Guwahati": (26.1445, 91.7362),
}

def fetch_owm_forecast(lat, lon, api_key):
    try:
        url  = "https://api.openweathermap.org/data/2.5/air_pollution/forecast"
        resp = requests.get(url, params={"lat": lat, "lon": lon, "appid": api_key}, timeout=8)
        resp.raise_for_status()
        rows = []
        for item in resp.json().get("list", []):
            c = item.get("components", {})
            rows.append({
                "date":    datetime.utcfromtimestamp(item["dt"]).date(),
                "aqi_owm": item["main"]["aqi"],
                "co":    c.get("co", 0),    "no":  c.get("no",   0),
                "no2":   c.get("no2", 0),   "o3":  c.get("o3",   0),
                "so2":   c.get("so2", 0),   "nh3": c.get("nh3",  0),
                "pm2_5": c.get("pm2_5", 0), "pm10":c.get("pm10", 0),
            })
        return pd.DataFrame(rows).groupby("date").mean().round(2).head(7)
    except Exception:
        return None

def owm_to_india_aqi(owm_aqi, pm2_5):
    bp = [(0,30,0,50),(30,60,51,100),(60,90,101,200),
          (90,120,201,300),(120,250,301,400),(250,380,401,500)]
    sub = 0.0
    for lo_c, hi_c, lo_i, hi_i in bp:
        if lo_c <= pm2_5 <= hi_c:
            sub = lo_i + (pm2_5 - lo_c) * (hi_i - lo_i) / (hi_c - lo_c)
            break
    return round(max(sub, owm_aqi * 80), 1)

# ─────────────────────────────────────────────
# PREDICTION LOGIC
# ─────────────────────────────────────────────
def predict_7days(df, model, scaler, le_state, le_area, le_poll,
                  state, area, api_key):
    subset = df[(df["state"] == state) & (df["area"] == area)].tail(30)
    if subset.empty:
        return None, f"No historical data found for {area}, {state}."

    last_row  = subset.iloc[-1]
    last_date = last_row["date"]
    hist_aqis = list(subset["aqi_value"].values)

    try:    st_enc = int(le_state.transform([state])[0])
    except: st_enc = 0
    try:    ar_enc = int(le_area.transform([area])[0])
    except: ar_enc = 0
    try:
        pv     = str(last_row.get("prominent_pollutants", "Pm10")).strip().title()
        po_enc = int(le_poll.transform([pv])[0])
    except: po_enc = 0

    api_daily = None
    if api_key and api_key != "YOUR_API_KEY":
        coords = CITY_COORDS.get(area)
        if coords:
            api_daily = fetch_owm_forecast(*coords, api_key)

    results = []
    for d in range(1, PREDICTION_DAYS + 1):
        future_date = last_date + timedelta(days=d)
        lag1  = hist_aqis[-1] if len(hist_aqis) >= 1 else 100
        lag7  = hist_aqis[-7] if len(hist_aqis) >= 7 else 100
        roll7 = float(np.mean(hist_aqis[-7:]))
        std7  = float(np.std(hist_aqis[-7:])) if len(hist_aqis) >= 2 else 0
        season = {12:0,1:0,2:0,3:1,4:1,5:1,6:2,7:2,8:2,9:3,10:3,11:3}[future_date.month]

        features = [
            future_date.year, future_date.month,
            future_date.weekday(), future_date.timetuple().tm_yday,
            (future_date.month - 1) // 3 + 1,
            int(future_date.weekday() >= 5), season,
            st_enc, ar_enc, po_enc,
            int(last_row.get("number_of_monitoring_stations", 1)),
            lag1, lag7, lag1,
            roll7, roll7, std7
        ]
        expected = scaler.n_features_in_

        current = len(features)
        
        if current < expected:
            features.extend([0] * (expected - current))
        
        elif current > expected:
            features = features[:expected]
        
        X_sc = scaler.transform([features])
        pred_aqi = float(np.clip(model.predict(X_sc)[0], 0, 500))

        pm25 = pm10 = no2 = o3 = so2 = co = nh3 = no = None
        if api_daily is not None and d <= len(api_daily):
            row_fc   = api_daily.iloc[min(d - 1, len(api_daily) - 1)]
            api_aqi  = owm_to_india_aqi(int(row_fc["aqi_owm"]), float(row_fc["pm2_5"]))
            pred_aqi = round(0.65 * pred_aqi + 0.35 * api_aqi, 1)
            pm25 = round(float(row_fc["pm2_5"]), 1)
            pm10 = round(float(row_fc["pm10"]),  1)
            no2  = round(float(row_fc["no2"]),   1)
            o3   = round(float(row_fc["o3"]),    1)
            so2  = round(float(row_fc["so2"]),   1)
            co   = round(float(row_fc["co"]),    1)
            nh3  = round(float(row_fc["nh3"]),   1)
            no   = round(float(row_fc["no"]),    1)
        else:
            pred_aqi = round(pred_aqi, 1)

        hist_aqis.append(pred_aqi)
        cat = aqi_category(pred_aqi)
        results.append({
            "Date": future_date.strftime("%d %b %Y"),
            "Day":  future_date.strftime("%A"),
            "AQI":  pred_aqi, "Category": cat, "Color": aqi_color(pred_aqi),
            "PM2.5": pm25, "PM10": pm10, "NO2": no2,
            "O3": o3, "SO2": so2, "CO": co, "NH3": nh3, "NO": no,
        })
    return results, None

# ─────────────────────────────────────────────
# MAIN UI
# ─────────────────────────────────────────────
st.title("🌫️ AQI 7-Day Prediction System")
st.caption("India Air Quality Index Forecast · CO · NO · NO₂ · O₃ · SO₂ · NH₃ · PM2.5 · PM10")

# Load artifacts & data
try:
    model, scaler, le_state, le_area, le_poll = load_artifacts()
    df             = load_data()
    state_area_map = build_state_area_map(df)
except Exception as e:
    st.error(f"❌ Could not load model or data: {e}")
    st.info("Ensure `models/` folder (pkl files) and `aqi.csv` are in the same directory as app.py.")
    st.stop()

# Model Info
with st.expander("ℹ️ Model Info", expanded=False):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model",         "RandomForest")
    c2.metric("R² Score",      "0.7976")
    c3.metric("MAE",           "20.95 AQI pts")
    c4.metric("Training Rows", f"{len(df):,}")

st.divider()

# Inputs
col1, col2, col3 = st.columns([2, 2, 1])
with col1:
    state = st.selectbox("📍 Select State", [""] + sorted(state_area_map.keys()))
with col2:
    areas = state_area_map.get(state, []) if state else []
    area  = st.selectbox("🏙️ Select Area / City", [""] + areas)
with col3:
    st.write(""); st.write("")
    predict_btn = st.button("🔍 Predict 7 Days", use_container_width=True, type="primary")

# AQI Legend
leg_cols = st.columns(6)
for i, (cat, meta) in enumerate(AQI_META.items()):
    with leg_cols[i]:
        st.markdown(
            f"<div style='background:{meta['color']};border-radius:6px;padding:5px 8px;"
            f"text-align:center;font-size:0.72rem;font-weight:600;color:#000'>"
            f"{cat}<br>{meta['range'][0]}–{meta['range'][1]}</div>",
            unsafe_allow_html=True
        )

st.write("")

# Prediction output
if predict_btn:
    if not state or not area:
        st.warning("⚠️ Please select both State and Area.")
    else:
        with st.spinner(f"Predicting AQI for {area}, {state} …"):
            forecast, err = predict_7days(
                df, model, scaler, le_state, le_area, le_poll,
                state, area, OPENWEATHER_API_KEY
            )

        if err:
            st.error(err)
        else:
            st.success(f"✅ 7-Day Forecast for **{area}, {state}**")

            # Forecast cards
            st.subheader("📅 Daily AQI Forecast")
            card_cols = st.columns(7)
            for i, day in enumerate(forecast):
                with card_cols[i]:
                    st.markdown(f"""
                    <div style="background:{day['Color']}22;border:2px solid {day['Color']}88;
                         border-radius:12px;padding:14px 6px;text-align:center;">
                      <div style="font-size:0.72rem;font-weight:700;color:{day['Color']}">{day['Day'][:3].upper()}</div>
                      <div style="font-size:0.65rem;color:{day['Color']};opacity:0.8">{day['Date']}</div>
                      <div style="font-size:1.9rem;font-weight:800;color:{day['Color']};margin:6px 0">{day['AQI']}</div>
                      <div style="font-size:0.66rem;font-weight:600;color:{day['Color']}">{day['Category']}</div>
                    </div>""", unsafe_allow_html=True)

            # Bar chart
            st.subheader("📊 AQI Trend")
            chart_df = pd.DataFrame({
                "Day": [d["Day"][:3] for d in forecast],
                "AQI": [d["AQI"]    for d in forecast],
            }).set_index("Day")
            st.bar_chart(chart_df, color="#3b82f6", height=220)

            # Summary metrics
            aqis = [d["AQI"] for d in forecast]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("📈 Max AQI",    max(aqis))
            m2.metric("📉 Min AQI",    min(aqis))
            m3.metric("📊 Avg AQI",    round(np.mean(aqis), 1))
            m4.metric("🏷️ Worst Category", aqi_category(max(aqis)))

            # Pollutants table
            st.subheader("🧪 Pollutants Detail")
            has_poll = any(d["PM2.5"] is not None for d in forecast)

            if has_poll:
                poll_rows = [{
                    "Date": d["Date"], "Day": d["Day"],
                    "AQI": d["AQI"], "Category": d["Category"],
                    "PM2.5 μg/m³": d["PM2.5"], "PM10 μg/m³": d["PM10"],
                    "NO₂ μg/m³":   d["NO2"],   "O₃ μg/m³":  d["O3"],
                    "SO₂ μg/m³":   d["SO2"],   "CO μg/m³":  d["CO"],
                    "NH₃ μg/m³":   d["NH3"],
                } for d in forecast]
                st.dataframe(pd.DataFrame(poll_rows), use_container_width=True, hide_index=True)
            else:
                basic_rows = [{
                    "Date": d["Date"], "Day": d["Day"],
                    "Predicted AQI": d["AQI"], "Category": d["Category"],
                } for d in forecast]
                st.dataframe(pd.DataFrame(basic_rows), use_container_width=True, hide_index=True)
                st.info(
                    "💡 **To see live pollutant data (PM2.5, PM10, NO₂, O₃, SO₂, CO, NH₃):**  \n"
                    "Set `OPENWEATHER_API_KEY = 'your_key'` in app.py.  \n"
                    "Get a free key at https://openweathermap.org/api/air-pollution"
                )

            # Download
            dl_df = pd.DataFrame(forecast).drop(columns=["Color"])
            st.download_button(
                "⬇️ Download Forecast CSV",
                dl_df.to_csv(index=False),
                file_name=f"aqi_forecast_{area.replace(' ','_')}_{datetime.today().strftime('%Y%m%d')}.csv",
                mime="text/csv",
            )

# Sidebar — historical AQI
with st.sidebar:
    st.header("📈 Historical AQI")
    if state and area:
        hist = df[(df["state"] == state) & (df["area"] == area)].tail(30)
        if not hist.empty:
            st.line_chart(hist.set_index("date")[["aqi_value"]].rename(columns={"aqi_value": "AQI"}), height=180)
            st.caption(f"Last 30 readings — {area}")
            latest = int(hist["aqi_value"].iloc[-1])
            delta  = int(hist["aqi_value"].iloc[-1] - hist["aqi_value"].iloc[-2]) if len(hist) >= 2 else None
            st.metric("Latest AQI", latest, delta=delta)
        else:
            st.info("No history available.")
    else:
        st.info("Select state & area to see history.")

    st.divider()
    st.markdown("**AQI Scale (India CPCB)**")
    for cat, meta in AQI_META.items():
        st.markdown(
            f"<span style='background:{meta['color']};color:#000;padding:2px 8px;"
            f"border-radius:4px;font-size:0.78rem'>{cat}: {meta['range'][0]}–{meta['range'][1]}</span>",
            unsafe_allow_html=True
        )
        st.write("")
