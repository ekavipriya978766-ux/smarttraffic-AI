"""
dashboard.py  -  Streamlit dashboard for SmartTraffic AI

Run (from the project root folder):
    streamlit run app/dashboard.py
"""
import sys
from datetime import date, time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

# Let Python find the src/ folder
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from config import LOCATION_NAME, MODEL_DIR, LEVELS          # noqa: E402
from database import load_prediction_log, load_traffic_data, log_prediction  # noqa: E402
from peak_hours import find_peak_hours, format_hours, hourly_profile, quietest_hours  # noqa: E402
from predict import load_models, predict_next_hour           # noqa: E402
from routes import suggest_alternatives                      # noqa: E402
from utils import load_json                                  # noqa: E402

st.set_page_config(page_title="SmartTraffic AI", page_icon="🚦", layout="wide")
st.title("🚦 SmartTraffic AI")
st.info(
    "**Data source: HISTORICAL dataset (Metro Interstate Traffic Volume, I-94, 2012-2018).** "
    "This is NOT live traffic monitoring. Predictions are model estimates learned from past data."
)

# ---------- Check that the project steps were run ----------
if not (MODEL_DIR / "rf_regressor.joblib").exists():
    st.error("Models not found. Run these first:\n\n"
             "`python src/preprocess.py` and then `python src/train_model.py`")
    st.stop()


@st.cache_data
def get_data():
    return load_traffic_data()


@st.cache_resource
def get_models():
    return load_models()


data = get_data()
models = get_models()
metrics = load_json(MODEL_DIR / "metrics.json")

peak_hours = find_peak_hours(data)
quiet_text = format_hours(quietest_hours(data))

# ---------- Sidebar: user inputs ----------
with st.sidebar:
    st.header("Input")
    location = st.selectbox("Location", [LOCATION_NAME])
    st.caption("Only one location exists in this dataset.")
    chosen_date = st.date_input("Date", value=date.today())
    chosen_time = st.time_input("Time", value=time(8, 0))
    weather = st.selectbox("Weather", list(models["weather_map"].keys()))
    temp_c = st.number_input("Temperature (°C)", min_value=-40.0, max_value=50.0, value=15.0)
    rain = st.number_input("Rain in last hour (mm)", min_value=0.0, max_value=100.0, value=0.0)
    snow = st.number_input("Snow in last hour (mm)", min_value=0.0, max_value=100.0, value=0.0)
    clouds = st.slider("Cloud cover (%)", 0, 100, 40)
    holiday = st.checkbox("Public holiday")
    vehicle_count = st.number_input(
        "Vehicle count (this hour)", min_value=0, max_value=10000,
        value=int(data["traffic_volume"].median()), step=100,
    )
    predict_clicked = st.button("Predict", type="primary")

if predict_clicked:
    inputs = {
        "date": chosen_date, "hour": chosen_time.hour, "weather_main": weather,
        "temp_c": temp_c, "rain_1h": rain, "snow_1h": snow, "clouds_all": clouds,
        "is_holiday": holiday, "vehicle_count": vehicle_count,
    }
    result = predict_next_hour(inputs)
    st.session_state["result"] = result
    log_prediction({
        "date": chosen_date, "hour": chosen_time.hour, "weather": weather,
        "vehicle_count": vehicle_count, "current_level": result["current_level"],
        "next_volume": result["next_volume"], "next_level": result["next_level"],
    })

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Prediction", "Traffic graphs", "Peak hours", "Model performance", "Prediction log"]
)

# ---------- Tab 1: Prediction ----------
with tab1:
    res = st.session_state.get("result")
    if res is None:
        st.write("Fill the inputs in the sidebar and click **Predict**.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Level now (from vehicle count)", res["current_level"])
        c2.metric("Predicted next-hour vehicles", f"{res['next_volume']:.0f}")
        c3.metric("Predicted next-hour level", res["next_level"])
        c4.metric("Estimate at +30 min", f"{res['est_30min']:.0f}")
        st.caption(
            "The dataset is hourly, so the +30 min value is only a straight-line estimate "
            "between the current count and the next-hour prediction."
        )

        if res["next_level"] == "High":
            st.error("⚠️ HIGH TRAFFIC WARNING: heavy congestion expected in the next hour.")
        elif res["next_level"] == "Medium":
            st.warning("Moderate traffic expected in the next hour.")
        else:
            st.success("Low traffic expected in the next hour.")

        st.subheader("Model confidence (Random Forest)")
        st.bar_chart(pd.Series(res["probabilities"]))

        st.subheader("Alternative suggestions")
        st.caption("Rule-based suggestions, not live routing (the dataset has no map data).")
        for tip in suggest_alternatives(res["next_level"], quiet_text):
            st.write("- " + tip)

# ---------- Tab 2: Graphs ----------
with tab2:
    st.subheader("Average traffic by hour of day")
    fig, ax = plt.subplots(figsize=(8, 3.5))
    hourly_profile(data).plot(ax=ax, marker="o")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Avg vehicles / hour")
    ax.grid(alpha=0.3)
    st.pyplot(fig)

    st.subheader("Average traffic by day of week")
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    by_day = data.groupby("day_of_week")["traffic_volume"].mean()
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.bar([days[i] for i in by_day.index], by_day.values)
    ax.set_ylabel("Avg vehicles / hour")
    st.pyplot(fig)

    st.subheader("Look at one historical day")
    min_d, max_d = data["date_time"].min().date(), data["date_time"].max().date()
    pick = st.date_input("Historical date", value=max_d, min_value=min_d, max_value=max_d, key="hist")
    day_df = data[data["date_time"].dt.date == pick]
    if day_df.empty:
        st.write("No records for this date in the dataset.")
    else:
        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.plot(day_df["hour"], day_df["traffic_volume"], marker="o")
        ax.set_xlabel("Hour")
        ax.set_ylabel("Vehicles")
        ax.grid(alpha=0.3)
        st.pyplot(fig)

# ---------- Tab 3: Peak hours ----------
with tab3:
    st.subheader("Peak-hour analysis (historical)")
    st.write(f"**Peak hours (all days):** {format_hours(peak_hours)}")
    st.write(f"**Quietest hours:** {quiet_text}")

    fig, ax = plt.subplots(figsize=(8, 3.5))
    hourly_profile(data[data["is_weekend"] == 0]).plot(ax=ax, label="Weekday")
    hourly_profile(data[data["is_weekend"] == 1]).plot(ax=ax, label="Weekend")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Avg vehicles / hour")
    ax.legend()
    ax.grid(alpha=0.3)
    st.pyplot(fig)

    st.write(f"**Weekday peak hours:** {format_hours(find_peak_hours(data[data['is_weekend'] == 0]))}")
    st.write(f"**Weekend peak hours:** {format_hours(find_peak_hours(data[data['is_weekend'] == 1]))}")

# ---------- Tab 4: Model performance ----------
with tab4:
    st.subheader("Test results (last 20% of the data, in time order)")
    st.caption(f"Test period: {metrics['test_period'][0]} to {metrics['test_period'][1]}")
    t = metrics["thresholds"]
    st.write(f"Level rule: Low ≤ {t['low_max']:.0f} < Medium ≤ {t['high_min']:.0f} < High (vehicles/hour)")
    st.write("**Classification (next-hour level)**")
    st.dataframe(pd.DataFrame(metrics["classification"]).T.round(4))
    st.write("**Regression (next-hour vehicle count)**")
    st.dataframe(pd.DataFrame(metrics["regression"]).T.round(3))
    st.write("**Random Forest confusion matrix** (rows = actual, columns = predicted)")
    st.dataframe(pd.DataFrame(metrics["rf_confusion_matrix"],
                              index=metrics["labels"], columns=metrics["labels"]))

# ---------- Tab 5: Log ----------
with tab5:
    st.subheader("Predictions made from this dashboard (SQLite)")
    st.dataframe(load_prediction_log())
