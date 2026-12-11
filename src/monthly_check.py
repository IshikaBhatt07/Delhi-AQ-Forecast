import sys
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import build

warnings.filterwarnings("ignore")

if len(sys.argv) < 2:
    sys.exit("Usage: python src/monthly_check.py <dataset_csv> [horizon]")

h = int(sys.argv[2]) if len(sys.argv) > 2 else 24

TRAIN_END = "2025-09-30"
VAL_START, VAL_END = "2025-10-01", "2025-12-31 23:59"
TEST_START = "2026-01-01"

df = pd.read_csv(sys.argv[1], index_col="timestamp", parse_dates=True)
om_cols = [c for c in df.columns if c.startswith("om_")]

core = build(df, h).dropna()
feats = [c for c in core.columns if c != "target"]
fw = df[om_cols].shift(-h).add_prefix("fw_").reindex(core.index)

variants = {"A base": core[feats], "C + weather at forecast time": core[feats].join(fw)}
idx = core.index
tr, va, te = idx <= pd.Timestamp(TRAIN_END), (idx >= VAL_START) & (idx <= pd.Timestamp(VAL_END)), idx >= TEST_START
y = core["target"]

preds = {}
for name, X in variants.items():
    model = lgb.LGBMRegressor(
        n_estimators=1500, learning_rate=0.03, num_leaves=15, min_child_samples=40,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1,
    )
    model.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], eval_metric="l1",
              callbacks=[lgb.early_stopping(50, verbose=False)])
    preds[name] = pd.Series(model.predict(X), index=idx)

rows = []
for label, mask in [("validation", va), ("test", te)]:
    part = core[mask]
    months = part.index.to_period("M")
    for m in sorted(set(months)):
        sel = months == m
        row = {"set": label, "month": str(m), "avg_PM2.5": part["target"][sel].mean(), "hours": int(sel.sum())}
        for name in variants:
            row[name] = (part["target"][sel] - preds[name][part.index][sel]).abs().mean()
        rows.append(row)

out = pd.DataFrame(rows)
out["weather_helps_by"] = out["A base"] - out["C + weather at forecast time"]
print(f"Horizon {h} h. MAE by month (ug/m3). Positive 'weather_helps_by' means forecast-time weather lowered the error.")
print(out.round(1).to_string(index=False))

winter = out[out["month"].str[-2:].isin(["10", "11", "12", "01", "02", "03"])]
print("\nAverage over the smog-season months (Oct to Mar) in the list above:")
print(winter[["A base", "C + weather at forecast time", "weather_helps_by"]].mean().round(1).to_string())
