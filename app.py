import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st
import tensorflow as tf

# ------------------------------------------------------------------
# 1. Page Setup & Constants (from Notebook)
# ------------------------------------------------------------------
st.set_page_config(page_title="Aberdeen Rain Predictor", page_icon="🌧️")
st.title("🌧️ Aberdeen Next-Day Rain Predictor")
st.write("Uses the trained **1D CNN** model with live Open-Meteo weather data.")

LAT, LON = 57.1497, -2.0943
TIMEZONE = "Europe/London"
THRESHOLD = 0.36  # Validation-tuned threshold from Step 3

HOURLY_VARS = [
    "pressure_msl",
    "relative_humidity_2m",
    "temperature_2m",
    "dew_point_2m",
    "cloud_cover",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_gusts_10m",
    "precipitation",
    "rain",
    "showers",
    "snowfall",
    "weather_code",
    "vapour_pressure_deficit",
]

FEATURE_COLS = [
    "press_00", "press_06", "press_12", "press_18",
    "press_min", "press_max", "press_tendency",
    "rh_00", "rh_06", "rh_12", "rh_18",
    "temp_00", "temp_06", "temp_12", "temp_18",
    "temp_min", "temp_max",
    "dew_00", "dew_06", "dew_12", "dew_18",
    "dew_spread_12", "dew_spread_min",
    "cloud_00", "cloud_06", "cloud_12", "cloud_18",
    "wind_u", "wind_v", "wind_max", "gust_max",
    "precip_sum", "precip_hours",
    "precip_n", "precip_m", "precip_a", "precip_e",
    "vpd_12", "vpd_max",
    "weather_code_max",
    "doy_sin", "doy_cos",
]

D_PLUS_1_MASK_COLS = [
    "precip_sum", "precip_hours",
    "precip_n", "precip_m", "precip_a", "precip_e",
]

# ------------------------------------------------------------------
# 2. Load Saved Model & Scaler
# ------------------------------------------------------------------
@st.cache_resource
def load_assets():
    model = tf.keras.models.load_model("cnn_model.keras")
    scaler = joblib.load("scaler.joblib")
    return model, scaler

try:
    model, scaler = load_assets()
except Exception as e:
    st.error(f"Could not load model/scaler files (`cnn_model.keras`, `scaler.joblib`): {e}")
    st.stop()

# ------------------------------------------------------------------
# 3. Live Open-Meteo Fetch & 42-Feature Engineering
# ------------------------------------------------------------------
def build_daily_features(hourly_df: pd.DataFrame) -> pd.DataFrame:
    df = hourly_df.copy()
    df["time"] = pd.to_datetime(df["time"])
    df["date"] = df["time"].dt.date
    df["hour"] = df["time"].dt.hour

    # Wind components (meteorological convention: blowing FROM direction)
    rad = np.deg2rad(df["wind_direction_10m"])
    df["u"] = -df["wind_speed_10m"] * np.sin(rad)
    df["v"] = -df["wind_speed_10m"] * np.cos(rad)
    df["dew_spread"] = df["temperature_2m"] - df["dew_point_2m"]

    rows = []
    for d, g in df.groupby("date"):
        if len(g) < 24:
            continue
        g = g.set_index("hour")

        def at(col, h):
            return float(g.loc[h, col]) if h in g.index else float(g[col].mean())

        doy = pd.Timestamp(d).dayofyear
        row = {
            "date": str(d),
            "press_00": at("pressure_msl", 0),
            "press_06": at("pressure_msl", 6),
            "press_12": at("pressure_msl", 12),
            "press_18": at("pressure_msl", 18),
            "press_min": float(g["pressure_msl"].min()),
            "press_max": float(g["pressure_msl"].max()),
            "press_tendency": at("pressure_msl", 18) - at("pressure_msl", 0),
            "rh_00": at("relative_humidity_2m", 0),
            "rh_06": at("relative_humidity_2m", 6),
            "rh_12": at("relative_humidity_2m", 12),
            "rh_18": at("relative_humidity_2m", 18),
            "temp_00": at("temperature_2m", 0),
            "temp_06": at("temperature_2m", 6),
            "temp_12": at("temperature_2m", 12),
            "temp_18": at("temperature_2m", 18),
            "temp_min": float(g["temperature_2m"].min()),
            "temp_max": float(g["temperature_2m"].max()),
            "dew_00": at("dew_point_2m", 0),
            "dew_06": at("dew_point_2m", 6),
            "dew_12": at("dew_point_2m", 12),
            "dew_18": at("dew_point_2m", 18),
            "dew_spread_12": at("dew_spread", 12),
            "dew_spread_min": float(g["dew_spread"].min()),
            "cloud_00": at("cloud_cover", 0),
            "cloud_06": at("cloud_cover", 6),
            "cloud_12": at("cloud_cover", 12),
            "cloud_18": at("cloud_cover", 18),
            "wind_u": float(g["u"].mean()),
            "wind_v": float(g["v"].mean()),
            "wind_max": float(g["wind_speed_10m"].max()),
            "gust_max": float(g["wind_gusts_10m"].max()),
            "precip_sum": float(g["precipitation"].sum()),
            "precip_hours": float((g["precipitation"] > 0).sum()),
            "precip_n": float(g.loc[0:5, "precipitation"].sum()),
            "precip_m": float(g.loc[6:11, "precipitation"].sum()),
            "precip_a": float(g.loc[12:17, "precipitation"].sum()),
            "precip_e": float(g.loc[18:23, "precipitation"].sum()),
            "vpd_12": at("vapour_pressure_deficit", 12),
            "vpd_max": float(g["vapour_pressure_deficit"].max()),
            "weather_code_max": float(g["weather_code"].max()),
            "doy_sin": float(np.sin(2 * np.pi * doy / 365.25)),
            "doy_cos": float(np.cos(2 * np.pi * doy / 365.25)),
        }
        rows.append(row)

    return pd.DataFrame(rows)


@st.cache_data(ttl=1800)
def fetch_live_window():
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": LAT,
        "longitude": LON,
        "hourly": ",".join(HOURLY_VARS),
        "past_days": 2,
        "forecast_days": 2,
        "timezone": TIMEZONE,
    }
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    hourly_df = pd.DataFrame(resp.json()["hourly"])

    daily_df = build_daily_features(hourly_df).sort_values("date").tail(4).reset_index(drop=True)
    if len(daily_df) != 4:
        raise ValueError(f"Expected 4 complete days [D-2, D-1, D, D+1], got {len(daily_df)}.")

    target_date = daily_df.loc[3, "date"]

    # Zero out D+1 precipitation features to match training leakage-prevention mask
    raw_seq = daily_df[FEATURE_COLS].copy()
    raw_seq.loc[3, D_PLUS_1_MASK_COLS] = 0.0

    scaled_seq = scaler.transform(raw_seq.values)  # Shape: (4, 42)
    return scaled_seq, target_date, daily_df["date"].tolist()

# ------------------------------------------------------------------
# 4. Fetch Live Forecast Window
# ------------------------------------------------------------------
try:
    sample, selected_date, window_dates = fetch_live_window()
    st.caption(f"Fetched 4-day window: `{window_dates[0]}` → `{window_dates[3]}` (Target: **{selected_date}**)")
except Exception as e:
    st.error(f"Failed to fetch live Open-Meteo forecast: {e}")
    st.stop()

# Show a summary of the 4-day input window [D-2, D-1, D, D+1] across 4 weather elements
preview_cols = ["temp_12", "wind_max", "cloud_12", "press_12"]
preview_indices = [FEATURE_COLS.index(c) for c in preview_cols]

window_df = pd.DataFrame(
    sample[:, preview_indices],
    index=["Day - 2", "Day - 1", "Today (D)", "Tomorrow (D+1)"],
    columns=["Temperature (12h)", "Max Wind", "Cloud Cover (12h)", "Pressure (12h)"],
)
st.subheader("Scaled Input Preview (Temperature, Wind, Cloud & Pressure)")
st.dataframe(window_df, use_container_width=True)

# ------------------------------------------------------------------
# 5. Run Prediction
# ------------------------------------------------------------------
if st.button("Predict Rain for Tomorrow", type="primary"):
    prob = float(model.predict(sample[np.newaxis, ...], verbose=0)[0][0])
    st.caption(f"Exact raw probability: `{prob:.6f}` | D+1 weather_code_max (scaled): `{sample[3, FEATURE_COLS.index('weather_code_max')]:.2f}`")
    will_rain = prob >= THRESHOLD

    st.metric(label="Predicted Rain Probability", value=f"{prob:.1%}")

    if will_rain:
        st.success(f"🌧️ **Rain Expected** on {selected_date} (Probability ≥ {THRESHOLD:.2f})")
    else:
        st.info(f"☀️ **No Rain Expected** on {selected_date} (Probability < {THRESHOLD:.2f})")