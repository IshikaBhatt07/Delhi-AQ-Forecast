"""Builds everything the app needs into app_data/ (small, safe to commit).
Usage: python src/prepare_app.py data/processed/dataset_2022_2026.csv data/processed/other_punjabi_bagh_2022_2026.csv
"""
import json
import sys
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from features import build

warnings.filterwarnings("ignore")
if len(sys.argv) < 3:
    sys.exit("Usage: python src/prepare_app.py <dataset_csv> <punjabi_bagh_csv>")

TRAIN_END = "2025-09-30"
REPLAY_START, REPLAY_END = "2025-10-01", "2026-04-30"
NOISE = 0.5
HORIZONS = [24, 48, 72]
OUT = Path("app_data")
(OUT / "models").mkdir(parents=True, exist_ok=True)

df = pd.read_csv(sys.argv[1], index_col="timestamp", parse_dates=True)
om_cols = [c for c in df.columns if c.startswith("om_")]
PARAMS = dict(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=40,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1)

spread = df.loc[:TRAIN_END, om_cols].std()
for h in HORIZONS:
    core = build(df, h).dropna().loc[:TRAIN_END]
    feats = [c for c in core.columns if c != "target"]
    fw = df[om_cols].shift(-h).add_prefix("fw_").reindex(core.index)
    rng = np.random.default_rng(0)
    fw_noisy = fw + rng.normal(0, 1, fw.shape) * (spread.rename(lambda c: "fw_" + c)).reindex(fw.columns).to_numpy() * NOISE
    Xw = core[feats].join(fw_noisy)
    m_w = lgb.LGBMRegressor(**PARAMS).fit(Xw, core["target"])
    m_n = lgb.LGBMRegressor(**PARAMS).fit(core[feats], core["target"])
    joblib.dump({"model": m_w, "features": list(Xw.columns)}, OUT / "models" / f"weather_h{h}.joblib")
    joblib.dump({"model": m_n, "features": feats}, OUT / "models" / f"noweather_h{h}.joblib")
    print(f"h={h}: replay models trained on {len(core)} rows up to {TRAIN_END}")

margin_start = pd.Timestamp(REPLAY_START) - pd.Timedelta(days=4)
margin_end = pd.Timestamp(REPLAY_END) + pd.Timedelta(days=5)
df.loc[margin_start:margin_end].to_csv(OUT / "replay.csv")
json.dump({"weather_columns": om_cols, "noise": NOISE, "train_end": TRAIN_END,
           "replay_start": REPLAY_START, "replay_end": REPLAY_END,
           "weather_spread": spread.to_dict()}, open(OUT / "meta.json", "w"), indent=2)

pb = pd.read_csv(sys.argv[2], index_col=0, parse_dates=True)
print("Punjabi Bagh columns:", list(pb.columns))
pcol = next((c for c in pb.columns if c.lower().replace(".", "").replace("_", "") in ("pm25", "pm25ugm3")), None)
if pcol is None:
    sys.exit("Could not find the PM2.5 column in the Punjabi Bagh file; paste the column list above to me.")
both = pd.concat([df["pm25"].rename("av"), pb[pcol].rename("pb")], axis=1).dropna()
m = both.resample("MS").mean()
m["ratio"] = m["av"] / m["pb"]
m["hours"] = both.resample("MS").size()
m[m["hours"] >= 100].to_csv(OUT / "ratio_monthly.csv")
print(m[m["hours"] >= 100]["ratio"].round(2).tail(12))
print("Done. Files in", OUT.resolve())
