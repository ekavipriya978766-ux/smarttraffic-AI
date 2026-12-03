"""
config.py  -  Ella settings oru edathula (all settings in one place)
"""
from pathlib import Path

# Project root folder (smarttraffic_ai/)
ROOT = Path(__file__).resolve().parents[1]

RAW_CSV = ROOT / "data" / "raw" / "Metro_Interstate_Traffic_Volume.csv"
PROCESSED_CSV = ROOT / "data" / "processed" / "traffic_clean.csv"
DB_PATH = ROOT / "database" / "traffic.db"
MODEL_DIR = ROOT / "models"

# The dataset has only ONE real location
LOCATION_NAME = "I-94 Westbound, Minneapolis - St Paul, MN (ATR station 301)"

LEVELS = ["Low", "Medium", "High"]

# Columns given to the ML models (input features)
FEATURES = [
    "hour", "day_of_week", "month", "is_weekend", "is_holiday",
    "temp_c", "rain_1h", "snow_1h", "clouds_all", "weather_code",
    "traffic_volume",   # vehicle count in the CURRENT hour
]
