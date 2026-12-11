import sys
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import build

warnings.filterwarnings("ignore")

if len(sys.argv) < 4:
    sys.exit("Usage: python src/gbm_neighbors.py <dataset_csv> <punjabi_bagh_csv> <chandni_chowk_csv> [horizon ...]")

horizons = [int(h) for h in sys.argv[4:]] or [24, 48, 72]

TRAIN_END = "2025-09-30"
VAL_START, VAL_END = "2025-10-01", "2025-12-31"
TEST_START = "2026-01-01"

df = pd.read_csv(sys.argv[1], index_col="timestamp", parse_dates=True)
pb = pd.read_csv(sys.argv[2], index_col="timestamp", parse_dates=True).reindex(df.index)
cc = pd.read_csv(sys.argv[3], index_col="timestamp", parse_dates=True).reindex(df.index)
om_cols = [c for c in df.columns if c.startswith("om_")]

for h in horizons:
    core = build(df, h).dropna()      # identical rows for every variant below
    idx = core.index
    feats_core = [c for c in core.columns if c != "target"]

    extra_nb = pd.DataFrame(index=df.index)
    extra_nb["pb_pm25_now"] = pb["pm25"].interpolate(limit=3, limit_area="inside")
    extra_nb["cc_pm25_now"] = cc["pm25"].interpolate(limit=3, limit_area="inside")
    extra_nb["pb_pm25_roll6"] = extra_nb["pb_pm25_now"].rolling(6, min_periods=3).mean()
    extra_nb["nb_mean_now"] = extra_nb[["pb_pm25_now", "cc_pm25_now"]].mean(axis=1)

    # Weather at the time being forecast. ERA5 values at t+h act like a PERFECT forecast,
    # so this variant is an upper bound for what a real weather forecast would give.
    extra_fw = df[om_cols].shift(-h).add_prefix("fw_")

    variants = {
        "A  base": [],
        "B  + neighbour stations": [extra_nb],
        "C  + weather at forecast time": [extra_fw],
        "D  + both": [extra_nb, extra_fw],
    }

    print(f"\n=== Horizon {h} h | rows: train {len(core.loc[:TRAIN_END])}, "
          f"validation {len(core.loc[VAL_START:VAL_END])}, test {len(core.loc[TEST_START:])}")
    rows = []
    for name, parts in variants.items():
        X = core[feats_core].copy()
        for p in parts:
            X = X.join(p.reindex(idx))        # NaNs here are fine: LightGBM handles them
        y = core["target"]
        tr, va, te = idx <= pd.Timestamp(TRAIN_END), (idx >= VAL_START) & (idx <= pd.Timestamp(VAL_END + " 23:59")), idx >= TEST_START

        model = lgb.LGBMRegressor(
            n_estimators=1500, learning_rate=0.03, num_leaves=15, min_child_samples=40,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1,
        )
        model.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], eval_metric="l1",
                  callbacks=[lgb.early_stopping(50, verbose=False)])
        for label, mask in [("validation", va), ("test", te)]:
            e = y[mask] - model.predict(X[mask])
            rows.append({"variant": "LightGBM " + name, "set": label,
                         "MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean())})

    ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    ridge.fit(core.loc[tr, feats_core], core.loc[tr, "target"])
    for label, mask in [("validation", va), ("test", te)]:
        part = core[mask]
        e = part["target"] - ridge.predict(part[feats_core])
        rows.append({"variant": "reference: Ridge", "set": label,
                     "MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean())})

    out = pd.DataFrame(rows)
    out[["MAE", "RMSE"]] = out[["MAE", "RMSE"]].round(1)
    print(out.sort_values(["set", "MAE"], ascending=[False, True]).to_string(index=False))

print("\nMAE and RMSE are in ug/m3. Lower is better.")
print("Variant C and D use real weather at the forecast time, so they are an upper bound, not a deployable score.")
