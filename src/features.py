import numpy as np
import pandas as pd

LAGS = [1, 2, 3, 6, 12, 24, 48]

def build(df, horizon=24):
    """Features at time t predict the observed PM2.5 value at t+horizon."""
    if "pm25" not in df:
        raise ValueError("Input data must contain pm25.")
    if horizon < 1:
        raise ValueError("horizon must be at least 1 hour.")

    pm_raw = df["pm25"].astype(float)
    pm = pm_raw.interpolate(limit=3, limit_area="inside")
    out = pd.DataFrame(index=df.index)
    out["pm25_now"] = pm

    for lag in LAGS:
        out[f"pm25_lag{lag}"] = pm.shift(lag)
    out["pm25_roll6"] = pm.rolling(6, min_periods=4).mean()
    out["pm25_roll24"] = pm.rolling(24, min_periods=16).mean()

    for col in ["pm10", "no2", "co", "o3"]:
        if col in df:
            out[col] = df[col].astype(float).interpolate(limit=3, limit_area="inside")

    # Weather at forecast origin t only; no future observed weather is used.
    for col in df.columns:
        if col.startswith("om_"):
            out[col] = df[col]

    hour, month = df.index.hour, df.index.month
    out["hour_sin"] = np.sin(2*np.pi*hour/24)
    out["hour_cos"] = np.cos(2*np.pi*hour/24)
    out["month_sin"] = np.sin(2*np.pi*month/12)
    out["month_cos"] = np.cos(2*np.pi*month/12)
    out["day_of_week"] = df.index.dayofweek
    out["target"] = pm_raw.shift(-horizon)  # never impute the evaluation target
    return out
