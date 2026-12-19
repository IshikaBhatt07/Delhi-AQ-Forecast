"""Turns forecast error into decision terms on the unseen winter (2025-10-01 to 2026-04-30):
how often the predicted CPCB stage is right, and how often a 'Poor or worse' hour is caught.
Run from the project root after prepare_app.py:  python src/stage_eval.py
"""
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from features import build

warnings.filterwarnings("ignore")
D = Path("app_data")
meta = json.load(open(D / "meta.json"))
df = pd.read_csv(D / "replay.csv", index_col=0, parse_dates=True)
om = meta["weather_columns"]
BANDS = [30, 60, 90, 120, 250]          # CPCB PM2.5 bands: Good, Satisfactory, Moderate, Poor, Very poor, Severe
ALERT = 120                              # 'Poor or worse' = above 120


def stage(v):
    return np.searchsorted(BANDS, np.asarray(v, dtype=float), side="left")


def scores(actual, pred):
    a, p = np.asarray(actual), np.asarray(pred)
    sa, sp = stage(a), stage(p)
    bad = a > ALERT
    flagged = p > ALERT
    return {
        "MAE": np.abs(a - p).mean(),
        "stage exact %": 100 * (sa == sp).mean(),
        "stage within 1 %": 100 * (np.abs(sa - sp) <= 1).mean(),
        "bad hours caught %": 100 * (flagged & bad).sum() / max(bad.sum(), 1),
        "false alarms % of alerts": 100 * (flagged & ~bad).sum() / max(flagged.sum(), 1),
    }


spread = pd.Series({"fw_" + k: v for k, v in meta["weather_spread"].items()})
rows = []
for h in [24, 48, 72]:
    core = build(df, h)
    core = core.loc[meta["replay_start"]:meta["replay_end"]]
    core = core[core["target"].notna() & core["pm25_now"].notna()]
    fw = df[om].shift(-h).add_prefix("fw_").reindex(core.index)
    rng = np.random.default_rng(1)
    fw_noisy = fw + rng.normal(0, 1, fw.shape) * spread.reindex(fw.columns).to_numpy() * meta["noise"]
    y = core["target"].to_numpy()
    base = core["pm25_now"].to_numpy()
    out = {"Persistence (repeat now)": base}
    for kind, label in [("noweather", "LightGBM, no weather"), ("weather", "LightGBM + simulated forecast weather")]:
        b = joblib.load(D / "models" / f"{kind}_h{h}.joblib")
        X = core.drop(columns="target")
        if kind == "weather":
            X = X.join(fw_noisy)
        out[label] = b["model"].predict(X[b["features"]])
    for name, pred in out.items():
        rows.append({"Horizon": f"{h} h", "Model": name, "Hours tested": len(y), **scores(y, pred)})

res = pd.DataFrame(rows).round(1)
res.to_csv(D / "stage_eval.csv", index=False)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
print(res.to_string(index=False))
print("\nMeaning: 'stage exact' = predicted CPCB band equals the real band. "
      "'bad hours caught' = of hours when real PM2.5 was above 120, how many the forecast also put above 120. "
      "'false alarms' = share of alerts raised when the real value was 120 or less.")
