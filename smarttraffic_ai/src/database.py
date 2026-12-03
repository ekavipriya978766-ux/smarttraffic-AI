"""
database.py  -  SQLite database functions
Tables:
  traffic_data     -> cleaned historical dataset
  prediction_log   -> every prediction made from the dashboard
"""
import sqlite3
from datetime import datetime

import pandas as pd

from config import DB_PATH


def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH)


def save_traffic_data(df):
    df = df.copy()
    df["date_time"] = df["date_time"].astype(str)
    conn = get_connection()
    df.to_sql("traffic_data", conn, if_exists="replace", index=False)
    conn.close()


def load_traffic_data():
    conn = get_connection()
    df = pd.read_sql("SELECT * FROM traffic_data", conn, parse_dates=["date_time"])
    conn.close()
    return df


def _create_log_table(conn):
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS prediction_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT,
            input_date TEXT,
            input_hour INTEGER,
            weather TEXT,
            vehicle_count INTEGER,
            current_level TEXT,
            predicted_next_volume REAL,
            predicted_next_level TEXT
        )
        """
    )


def log_prediction(record):
    conn = get_connection()
    _create_log_table(conn)
    conn.execute(
        """
        INSERT INTO prediction_log
        (created_at, input_date, input_hour, weather, vehicle_count,
         current_level, predicted_next_volume, predicted_next_level)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            str(record["date"]),
            int(record["hour"]),
            record["weather"],
            int(record["vehicle_count"]),
            record["current_level"],
            float(record["next_volume"]),
            record["next_level"],
        ),
    )
    conn.commit()
    conn.close()


def load_prediction_log(limit=50):
    conn = get_connection()
    _create_log_table(conn)
    df = pd.read_sql(
        f"SELECT * FROM prediction_log ORDER BY id DESC LIMIT {int(limit)}", conn
    )
    conn.close()
    return df
