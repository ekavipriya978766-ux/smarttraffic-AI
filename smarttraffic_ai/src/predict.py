"""
predict.py  -  Use the trained models for a new input
"""
import joblib
import pandas as pd

from config import FEATURES, MODEL_DIR
from utils import load_json, volume_to_level

_models = {}


def load_models():
    if not _models:
        _models["rf_cls"] = joblib.load(MODEL_DIR / "rf_classifier.joblib")
        _models["reg"] = joblib.load(MODEL_DIR / "rf_regressor.joblib")
        _models["weather_map"] = load_json(MODEL_DIR / "weather_map.json")
        _models["thresholds"] = load_json(MODEL_DIR / "thresholds.json")
    return _models


def predict_next_hour(inputs):
    """
    inputs keys: date, hour, weather_main, temp_c, rain_1h, snow_1h,
                 clouds_all, is_holiday, vehicle_count
    """
    m = load_models()
    d = inputs["date"]

    row = {
        "hour": inputs["hour"],
        "day_of_week": d.weekday(),
        "month": d.month,
        "is_weekend": int(d.weekday() >= 5),
        "is_holiday": int(inputs["is_holiday"]),
        "temp_c": inputs["temp_c"],
        "rain_1h": inputs["rain_1h"],
        "snow_1h": inputs["snow_1h"],
        "clouds_all": inputs["clouds_all"],
        "weather_code": m["weather_map"].get(inputs["weather_main"], -1),
        "traffic_volume": inputs["vehicle_count"],
    }
    X = pd.DataFrame([row])[FEATURES]

    next_volume = float(m["reg"].predict(X)[0])
    next_level = str(m["rf_cls"].predict(X)[0])
    probs = dict(zip(m["rf_cls"].classes_, m["rf_cls"].predict_proba(X)[0]))
    current_level = volume_to_level(inputs["vehicle_count"], m["thresholds"])

    # Dataset is HOURLY, so +30 min is only a straight-line ESTIMATE
    est_30 = inputs["vehicle_count"] + 0.5 * (next_volume - inputs["vehicle_count"])

    return {
        "current_level": current_level,
        "next_volume": next_volume,
        "next_level": next_level,
        "est_30min": est_30,
        "probabilities": {k: float(v) for k, v in probs.items()},
    }
