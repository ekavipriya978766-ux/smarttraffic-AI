"""
train_model.py  -  Step 3: Train and evaluate the models

Models:
  1) Random Forest Classifier  (primary)  -> next-hour Low/Medium/High
  2) Decision Tree Classifier  (compare)
  3) Random Forest Regressor              -> next-hour vehicle count

Run:  python src/train_model.py
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score,
                             recall_score)
from sklearn.tree import DecisionTreeClassifier

from config import FEATURES, LEVELS, MODEL_DIR
from database import load_traffic_data
from utils import save_json, volume_to_level


def class_metrics(y_true, y_pred):
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "F1-score": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def reg_metrics(y_true, y_pred):
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def main():
    try:
        df = load_traffic_data()
    except Exception:
        raise SystemExit("Database table not found. Run first:  python src/preprocess.py")
    df = df.sort_values("date_time").reset_index(drop=True)

    # ---- Time-based split: first 80% = train, last 20% = test ----
    # (Traffic is time-series data, so we test on the "future" part, not random rows)
    split = int(len(df) * 0.8)
    train, test = df.iloc[:split], df.iloc[split:]
    print(f"Train rows: {len(train)}  ({train['date_time'].min()} -> {train['date_time'].max()})")
    print(f"Test rows : {len(test)}  ({test['date_time'].min()} -> {test['date_time'].max()})")

    # ---- Congestion level thresholds (from TRAINING data only) ----
    # Low    : volume <= 25th percentile
    # Medium : between 25th and 75th percentile
    # High   : volume  > 75th percentile
    low_max, high_min = train["traffic_volume"].quantile([0.25, 0.75])
    thresholds = {"low_max": float(low_max), "high_min": float(high_min)}
    print(f"\nThresholds -> Low <= {low_max:.0f} | Medium | High > {high_min:.0f} vehicles/hour")

    def to_levels(series):
        return series.apply(lambda v: volume_to_level(v, thresholds))

    X_train, X_test = train[FEATURES], test[FEATURES]
    y_train_cls = to_levels(train["next_volume"])
    y_test_cls = to_levels(test["next_volume"])
    y_train_reg, y_test_reg = train["next_volume"], test["next_volume"]

    # ---- Baseline: "next hour level = current hour level" ----
    baseline_pred = to_levels(test["traffic_volume"])
    baseline_cls = class_metrics(y_test_cls, baseline_pred)
    baseline_reg = reg_metrics(y_test_reg, test["traffic_volume"])

    # ---- Classification: Random Forest vs Decision Tree ----
    rf = RandomForestClassifier(n_estimators=100, min_samples_leaf=5,
                                random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train_cls)
    rf_pred = rf.predict(X_test)

    dt = DecisionTreeClassifier(max_depth=10, min_samples_leaf=5, random_state=42)
    dt.fit(X_train, y_train_cls)
    dt_pred = dt.predict(X_test)

    rf_cls = class_metrics(y_test_cls, rf_pred)
    dt_cls = class_metrics(y_test_cls, dt_pred)

    print("\n=== Classification (next-hour congestion level) ===")
    table = pd.DataFrame({"Baseline (same as now)": baseline_cls,
                          "Decision Tree": dt_cls,
                          "Random Forest": rf_cls}).T
    print(table.round(4))
    print("\nRandom Forest detailed report:")
    print(classification_report(y_test_cls, rf_pred, zero_division=0))
    cm = confusion_matrix(y_test_cls, rf_pred, labels=LEVELS)
    print("Confusion matrix (rows=actual, cols=predicted):", LEVELS)
    print(cm)

    print("\nRandom Forest feature importance:")
    importance = pd.Series(rf.feature_importances_, index=FEATURES).sort_values(ascending=False)
    print(importance.round(4))

    # ---- Regression: next-hour vehicle count ----
    reg = RandomForestRegressor(n_estimators=100, min_samples_leaf=3,
                                random_state=42, n_jobs=-1)
    reg.fit(X_train, y_train_reg)
    reg_pred = reg.predict(X_test)
    rf_reg = reg_metrics(y_test_reg, reg_pred)

    print("\n=== Regression (next-hour vehicle count) ===")
    print(pd.DataFrame({"Baseline (same as now)": baseline_reg,
                        "Random Forest Regressor": rf_reg}).T.round(3))

    # ---- Save everything ----
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(rf, MODEL_DIR / "rf_classifier.joblib", compress=3)
    joblib.dump(dt, MODEL_DIR / "dt_classifier.joblib", compress=3)
    joblib.dump(reg, MODEL_DIR / "rf_regressor.joblib", compress=3)
    save_json(thresholds, MODEL_DIR / "thresholds.json")
    save_json({
        "train_rows": len(train), "test_rows": len(test),
        "test_period": [str(test["date_time"].min()), str(test["date_time"].max())],
        "thresholds": thresholds,
        "classification": {"Baseline (same as now)": baseline_cls,
                           "Decision Tree": dt_cls, "Random Forest": rf_cls},
        "regression": {"Baseline (same as now)": baseline_reg,
                       "Random Forest Regressor": rf_reg},
        "rf_confusion_matrix": cm.tolist(), "labels": LEVELS,
    }, MODEL_DIR / "metrics.json")
    print("\nModels + metrics saved in the models/ folder.")


if __name__ == "__main__":
    main()
