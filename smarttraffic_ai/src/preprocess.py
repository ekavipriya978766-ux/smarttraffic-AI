"""
preprocess.py  -  Step 2: Load -> Clean -> Feature engineering -> Save

Run:  python src/preprocess.py
"""
import pandas as pd

from config import RAW_CSV, PROCESSED_CSV, MODEL_DIR
from database import save_traffic_data
from utils import save_json


def find_raw_file():
    """Accept both .csv and .csv.gz"""
    if RAW_CSV.exists():
        return RAW_CSV
    gz = RAW_CSV.with_name(RAW_CSV.name + ".gz")
    if gz.exists():
        return gz
    raise FileNotFoundError(
        f"Dataset not found. Put Metro_Interstate_Traffic_Volume.csv in {RAW_CSV.parent}"
    )


def clean(df):
    print("\n--- Cleaning ---")
    df = df.copy()

    df["date_time"] = pd.to_datetime(df["date_time"])
    df = df.sort_values("date_time")

    # 1) Same hour repeated? keep only first row
    before = len(df)
    df = df.drop_duplicates(subset="date_time", keep="first")
    print(f"Duplicate hours removed : {before - len(df)}")

    # 2) Holiday column: missing -> "None"
    df["holiday"] = df["holiday"].fillna("None")

    # 3) Impossible values (sensor errors)
    before = len(df)
    df = df[df["temp"] > 0]            # 0 Kelvin is not possible
    print(f"Rows with temp = 0 K removed : {before - len(df)}")

    before = len(df)
    df = df[df["rain_1h"] < 500]       # 500 mm rain in 1 hour is a data error
    print(f"Rows with rain error removed : {before - len(df)}")

    return df.reset_index(drop=True)


def add_features(df):
    print("\n--- Feature engineering ---")
    df = df.copy()

    df["temp_c"] = df["temp"] - 273.15              # Kelvin -> Celsius
    df["hour"] = df["date_time"].dt.hour
    df["day_of_week"] = df["date_time"].dt.dayofweek  # 0 = Monday
    df["month"] = df["date_time"].dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_holiday"] = (df["holiday"] != "None").astype(int)

    # Weather text -> number (and save the mapping for the dashboard)
    weather_map = {name: i for i, name in enumerate(sorted(df["weather_main"].unique()))}
    df["weather_code"] = df["weather_main"].map(weather_map)
    save_json(weather_map, MODEL_DIR / "weather_map.json")

    # Target: traffic volume of the NEXT HOUR
    # (looked up by timestamp, so missing hours do not create wrong pairs)
    volume_by_time = df.set_index("date_time")["traffic_volume"]
    next_time = df["date_time"] + pd.Timedelta(hours=1)
    df["next_volume"] = next_time.map(volume_by_time)

    before = len(df)
    df = df.dropna(subset=["next_volume"])
    df["next_volume"] = df["next_volume"].astype(int)
    print(f"Rows without a next-hour record removed : {before - len(df)}")

    keep = [
        "date_time", "holiday", "weather_main", "weather_description",
        "hour", "day_of_week", "month", "is_weekend", "is_holiday",
        "temp_c", "rain_1h", "snow_1h", "clouds_all", "weather_code",
        "traffic_volume", "next_volume",
    ]
    return df[keep]


def main():
    path = find_raw_file()
    print(f"Reading: {path}")
    raw = pd.read_csv(path)

    print("\n--- Raw data ---")
    print("Shape:", raw.shape)
    print(raw.head())
    print("\nMissing values per column:")
    print(raw.isnull().sum())

    df = clean(raw)
    df = add_features(df)

    PROCESSED_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_CSV, index=False)
    save_traffic_data(df)

    print("\n--- Done ---")
    print("Final shape:", df.shape)
    print("Date range :", df["date_time"].min(), "to", df["date_time"].max())
    print(f"Saved CSV      : {PROCESSED_CSV}")
    print("Saved SQLite   : database/traffic.db (table: traffic_data)")


if __name__ == "__main__":
    main()
