"""
utils.py  -  Small helper functions
"""
import json
from pathlib import Path


def save_json(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def volume_to_level(volume, thresholds):
    """
    Vehicle count -> Low / Medium / High
    thresholds = {"low_max": ..., "high_min": ...}  (calculated from training data)
    """
    if volume <= thresholds["low_max"]:
        return "Low"
    if volume > thresholds["high_min"]:
        return "High"
    return "Medium"
