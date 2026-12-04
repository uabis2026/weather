import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st
import tensorflow as tf

# ------------------------------------------------------------------
# 1. Page Setup & Constants (Matched to Notebook)
# ------------------------------------------------------------------
st.set_page_config(page_title="Aberdeen Rain Predictor", page_icon="🌧️")
st.title("🌧️ Aberdeen Next-Day Rain Predictor")
st.write("Uses the trained **1D CNN** model with live Open-Meteo weather data.")

LAT, LON = 57.15, -2.10
TIMEZONE = "GMT"
THRESHOLD = 0.33  # Validation-tuned CNN threshold from Notebook

ORIGINAL_HOURLY_COLS = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "precipitation",
    "pressure_msl",
    "cloud_cover",
    "cloud_cover_low",
    "cloud_cover_mid",
    "cloud_cover_high",
    "vapour_pressure_deficit",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_gusts_10m",
    "sunshine_duration",
]

SYNOPTIC_HOURS = (0, 6, 12, 18)

FEATURE_COLUMNS = [
    "pressure_msl_h0", "pressure_msl_h6", "pressure_msl_h12", "pressure_msl_h18",
    "relative_humidity_2m_h0", "relative_humidity_2m_h6", "relative_humidity_2m_h12", "relative_humidity_2m_h18",
    "temperature_2m_h0", "temperature_2m_h6", "temperature_2m_h12", "temperature_2m_h18",
    "dew_point_2m_h0", "dew_point_2m_h6", "dew_point_2m_h12", "dew_point_2m_h18",
    "cloud_cover_h0", "cloud_cover_h6", "cloud_cover_h12", "cloud_cover_h18",
    "pres_min", "pres_max", "pres_range", "pres_trend",
    "vpd_mean", "rh_max",
    "wind_u", "wind_v", "wind_max", "gust_max",
    "precip_sum", "precip_hours",
    "precip_n", "precip_m", "precip_a", "precip_e",
    "cloud_low", "cloud_mid", "cloud_high", "sun_dur",
    "doy_sin", "doy_cos",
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
# 3. Live Open-Meteo Fetch & 42-Feature Engineering (from Notebook)
# ------------------------------------------------------------------
def build_daily_features(hourly_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate 24 hourly rows per GMT day into the exact 42 daily features."""
    hourly = hourly_df[["time"] + ORIGINAL_HOURLY_COLS].copy()
    hourly["time"] = pd.to_datetime(hourly["time"], errors="coerce")
    hourly = hourly.dropna(subset=["time"]).sort_values("time").reset_index(drop=True)

    hourly["date"] = hourly["time"].dt.normalize()
    hourly["hour"] = hourly["time"].dt.hour

    for column in ORIGINAL_HOURLY_COLS:
        hourly[column] = pd.to_numeric(hourly[column], errors="coerce").astype("float64")

    # Keep only complete 24-hour GMT days
    counts = hourly.groupby("date").size()
    complete_dates = counts[counts == 24].index
    hourly = hourly[hourly["date"].isin(complete_dates)].copy()

    by_day = hourly.groupby("date")
    features = pd.DataFrame(index=by_day.size().index)

    def value_at(column, hour):
        return hourly[hourly["hour"] == hour].set_index("date")[column].reindex(features.index)

    for column in ["pressure_msl", "relative_humidity_2m", "temperature_2m", "dew_point_2m", "cloud_cover"]:
        for hour in SYNOPTIC_HOURS:
            features[f"{column}_h{hour}"] = value_at(column, hour)

    features["pres_min"] = by_day["pressure_msl"].min()
    features["pres_max"] = by_day["pressure_msl"].max()
    features["pres_range"] = features["pres_max"] - features["pres_min"]
    features["pres_trend"] = features["pressure_msl_h18"] - features["pressure_msl_h0"]
    features["vpd_mean"] = by_day["vapour_pressure_deficit"].mean()
    features["rh_max"] = by_day["relative_humidity_2m"].max()

    radians = np.deg2rad(hourly["wind_direction_10m"])
    hourly["_u"] = -hourly["wind_speed_10m"] * np.sin(radians)
    hourly["_v"] = -hourly["wind_speed_10m"] * np.cos(radians)
    by_day = hourly.groupby("date")
    features["wind_u"] = by_day["_u"].mean()
    features["wind_v"] = by_day["_v"].mean()
    features["wind_max"] = by_day["wind_speed_10m"].max()
    features["gust_max"] = by_day["wind_gusts_10m"].max()

    features["precip_sum"] = by_day["precipitation"].sum()
    features["precip_hours"] = hourly.assign(wet=hourly["precipitation"] > 0).groupby("date")["wet"].sum()
    for first_hour, last_hour, name in [(0, 6, "n"), (6, 12, "m"), (12, 18, "a"), (18, 24, "e")]:
        block = hourly[(hourly["hour"] >= first_hour) & (hourly["hour"] < last_hour)]
        features[f"precip_{name}"] = block.groupby("date")["precipitation"].sum().reindex(features.index)

    features["cloud_low"] = by_day["cloud_cover_low"].mean()
    features["cloud_mid"] = by_day["cloud_cover_mid"].mean()
    features["cloud_high"] = by_day["cloud_cover_high"].mean()
    features["sun_dur"] = by_day["sunshine_duration"].sum()

    day_of_year = features.index.dayofyear.values
    features["doy_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    features["doy_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)

    features = features.replace([np.inf, -np.inf], np.nan)
    return features[FEATURE_COLUMNS]


@st.cache_data(ttl=1800)
def fetch_live_window():
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": LAT,
        "longitude": LON,
        "hourly": ",".join(ORIGINAL_HOURLY_COLS),
        "past_days": 3,
        "forecast_days": 2,
        "timezone": TIMEZONE,
    }
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    hourly_df = pd.DataFrame(resp.json()["hourly"])

    # Anchor on today's GMT date so window is strictly [D-2, D-1, D, D+1]
    today_gmt = pd.Timestamp.now(tz=TIMEZONE).normalize().tz_localize(None)
    expected_dates = [today_gmt + pd.Timedelta(days=offset) for offset in (-2, -1, 0, 1)]

    daily_df = build_daily_features(hourly_df)
    missing = [str(d.date()) for d in expected_dates if d not in daily_df.index]
    if missing:
        raise ValueError(f"Missing complete 24h GMT data for dates: {missing}")

    raw_seq = daily_df.loc[expected_dates, FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    scaled_seq = scaler.transform(raw_seq).astype(np.float32)  # Shape: (4, 42)
    window_dates = [str(d.date()) for d in expected_dates]
    return scaled_seq, raw_seq, window_dates[-1], window_dates

# ------------------------------------------------------------------
# 4. Fetch Live Forecast Window
# ------------------------------------------------------------------
try:
    sample, raw_sample, selected_date, window_dates = fetch_live_window()
    st.caption(f"Fetched 4-day GMT window: `{window_dates[0]}` → `{window_dates[3]}` (Target: **{selected_date}**)")
except Exception as e:
    st.error(f"Failed to fetch live Open-Meteo forecast: {e}")
    st.stop()

# Show a summary of the 4-day input window [D-2, D-1, D, D+1]
preview_cols = ["temperature_2m_h12", "wind_max", "cloud_cover_h12", "pressure_msl_h12", "precip_sum"]
preview_indices = [FEATURE_COLUMNS.index(c) for c in preview_cols]

window_df = pd.DataFrame(
    raw_sample[:, preview_indices],
    index=["Day - 2", "Day - 1", "Today (D)", "Tomorrow (D+1)"],
    columns=["Temp 12h (°C)", "Max Wind", "Cloud 12h (%)", "Pressure 12h (hPa)", "Precip Sum (mm)"],
)
st.subheader("Raw Input Summary (GMT)")
st.dataframe(window_df, use_container_width=True)

# ------------------------------------------------------------------
# 5. Run Prediction
# ------------------------------------------------------------------
if st.button("Predict Rain for Tomorrow", type="primary"):
    prob = float(model.predict(sample[np.newaxis, ...], verbose=0)[0][0])
    st.caption(f"Exact raw probability: `{prob:.6f}`")
    will_rain = prob >= THRESHOLD

    st.metric(label="Predicted Rain Probability", value=f"{prob:.1%}")

    if will_rain:
        st.success(f"🌧️ **Rain Expected** on {selected_date} (Probability ≥ {THRESHOLD:.2f})")
    else:
        st.info(f"☀️ **No Rain Expected** on {selected_date} (Probability < {THRESHOLD:.2f})")