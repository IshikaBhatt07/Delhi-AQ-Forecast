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

if len(sys.argv) < 2:
    sys.exit("Usage: python src/walk_forward.py <dataset_csv> [horizon ...]")

horizons = [int(h) for h in sys.argv[2:]] or [24, 48, 72]

# Each fold trains on everything before its test winter and is scored on that winter (Oct to Apr).
# Both winters were chosen because the Anand Vihar / Punjabi Bagh PM2.5 ratio stayed normal in them.
FOLDS = [
    ("winter 2024-25", "2024-09-30", "2024-10-01", "2025-04-30"),
    ("winter 2025-26", "2025-09-30", "2025-10-01", "2026-04-30"),
]

df = pd.read_csv(sys.argv[1], index_col="timestamp", parse_dates=True)
om_cols = [c for c in df.columns if c.startswith("om_")]

rows = []
for h in horizons:
    core = build(df, h).dropna()
    feats = [c for c in core.columns if c != "target"]
    fw = df[om_cols].shift(-h).add_prefix("fw_").reindex(core.index)
    X_base, X_fw = core[feats], core[feats].join(fw)

    for name, train_end, test_start, test_end in FOLDS:
        tr = core.index <= pd.Timestamp(train_end)
        te = (core.index >= test_start) & (core.index <= pd.Timestamp(test_end + " 23:59"))
        y = core["target"]
        preds = {
            "persistence": core["pm25_now"][te],
            "24h average": core["pm25_roll24"][te],
        }
        ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        ridge.fit(X_base[tr], y[tr])
        preds["Ridge"] = pd.Series(ridge.predict(X_base[te]), index=core.index[te])

        for label, X in [("LightGBM", X_base), ("LightGBM + forecast weather*", X_fw)]:
            model = lgb.LGBMRegressor(
                n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=40,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1,
            )
            model.fit(X[tr], y[tr])      # fixed settings: nothing is tuned on the test winter
            preds[label] = pd.Series(model.predict(X[te]), index=core.index[te])

        for model_name, p in preds.items():
            e = y[te] - p
            rows.append({"horizon": h, "fold": name, "model": model_name,
                         "MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean()),
                         "train_rows": int(tr.sum()), "test_rows": int(te.sum())})

res = pd.DataFrame(rows)
order = ["persistence", "24h average", "Ridge", "LightGBM", "LightGBM + forecast weather*"]
for h in horizons:
    part = res[res["horizon"] == h]
    print(f"\n=== Horizon {h} h: MAE (ug/m3), lower is better")
    table = part.pivot(index="model", columns="fold", values="MAE").reindex(order)
    table["average of folds"] = table.mean(axis=1)
    print(table.round(1).to_string())
    base = table.loc["persistence", "average of folds"]
    print(f"LightGBM is {100 * (1 - table.loc['LightGBM', 'average of folds'] / base):.0f}% better than persistence on average.")
print("\n* uses real weather at the forecast time (a perfect forecast), so it is an upper bound.")
first = res[res["horizon"] == horizons[0]].drop_duplicates("fold")
for _, r in first.iterrows():
    print(f"{r['fold']}: {r['train_rows']} training rows, {r['test_rows']} test rows (at {horizons[0]} h)")
