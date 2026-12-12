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
    sys.exit("Usage: python src/noise_test.py <dataset_csv> [horizon ...]")

horizons = [int(h) for h in sys.argv[2:]] or [24, 48, 72]

# 0 = perfect forecast. 0.5 = the weather forecast is off by about half of its normal day-to-day spread.
NOISE_LEVELS = [0.0, 0.25, 0.5, 1.0]

FOLDS = [
    ("winter 2024-25", "2024-09-30", "2024-10-01", "2025-04-30"),
    ("winter 2025-26", "2025-09-30", "2025-10-01", "2026-04-30"),
]

df = pd.read_csv(sys.argv[1], index_col="timestamp", parse_dates=True)
om_cols = [c for c in df.columns if c.startswith("om_")]


def fit_models(X_tr, y_tr):
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(X_tr, y_tr)
    gbm = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=40,
                            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1)
    gbm.fit(X_tr, y_tr)
    return {"Ridge": ridge, "LightGBM": gbm}


rows = []
for h in horizons:
    core = build(df, h).dropna()
    feats = [c for c in core.columns if c != "target"]
    fw_clean = df[om_cols].shift(-h).add_prefix("fw_").reindex(core.index)
    y = core["target"]

    for fold, train_end, test_start, test_end in FOLDS:
        tr = core.index <= pd.Timestamp(train_end)
        te = (core.index >= test_start) & (core.index <= pd.Timestamp(test_end + " 23:59"))
        spread = fw_clean[tr].std().to_numpy()

        persistence_err = (y[te] - core["pm25_now"][te]).abs().mean()
        rows.append({"horizon": h, "fold": fold, "setting": "persistence", "model": "-", "MAE": persistence_err})

        for name, m in fit_models(core[feats][tr], y[tr]).items():
            err = (y[te] - m.predict(core[feats][te])).abs().mean()
            rows.append({"horizon": h, "fold": fold, "setting": "no weather forecast", "model": name, "MAE": err})

        for level in NOISE_LEVELS:
            rng = np.random.default_rng(0)
            fw = fw_clean + rng.normal(0, 1, fw_clean.shape) * spread * level   # noise in training AND test
            X = core[feats].join(fw)
            for name, m in fit_models(X[tr], y[tr]).items():
                err = (y[te] - m.predict(X[te])).abs().mean()
                rows.append({"horizon": h, "fold": fold, "setting": f"forecast noise {level:.2f}", "model": name, "MAE": err})

res = pd.DataFrame(rows)
for h in horizons:
    part = res[res["horizon"] == h]
    table = part.pivot_table(index=["setting", "model"], columns="fold", values="MAE", sort=False)
    table["average of folds"] = table.mean(axis=1)
    print(f"\n=== Horizon {h} h: MAE (ug/m3), lower is better")
    print(table.round(1).to_string())
print("\nNoise is added to the weather inputs in both training and testing, so the model learns how far to trust them.")
print("Real forecast errors are smoother in time than this random noise, so treat this as a rough stress test.")
