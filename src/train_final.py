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

if len(sys.argv) < 2:
    sys.exit("Usage: python src/train_final.py <dataset_csv>")

# Train only on months where the Anand Vihar sensor agreed with its neighbour (see the ratio check).
TRAIN_END = "2026-04-30"
# The weather model is trained on deliberately imperfect weather, because a deployed app only gets forecasts.
NOISE = 0.5
HORIZONS = [24, 48, 72]
OUT = Path("models")
OUT.mkdir(exist_ok=True)

# Winter test scores from walk-forward evaluation (average of two winters, MAE in ug/m3)
EXPECTED_MAE = {
    "24": {"persistence": 69.9, "no_weather": 60.5, "with_weather_noise_0.5": 57.7},
    "48": {"persistence": 79.8, "no_weather": 66.5, "with_weather_noise_0.5": 62.1},
    "72": {"persistence": 82.9, "no_weather": 67.9, "with_weather_noise_0.5": 63.8},
}

df = pd.read_csv(sys.argv[1], index_col="timestamp", parse_dates=True)
om_cols = [c for c in df.columns if c.startswith("om_")]
PARAMS = dict(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=40,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1)

meta = {"train_end": TRAIN_END, "weather_noise_level": NOISE, "weather_columns": om_cols,
        "horizons": HORIZONS, "expected_winter_MAE": EXPECTED_MAE, "rows": {}}

for h in HORIZONS:
    core = build(df, h).dropna().loc[:TRAIN_END]
    feats = [c for c in core.columns if c != "target"]
    y = core["target"]

    fw = df[om_cols].shift(-h).add_prefix("fw_").reindex(core.index)
    spread = fw.std()
    rng = np.random.default_rng(0)
    fw_noisy = fw + rng.normal(0, 1, fw.shape) * spread.to_numpy() * NOISE
    X_weather = core[feats].join(fw_noisy)

    with_weather = lgb.LGBMRegressor(**PARAMS).fit(X_weather, y)
    no_weather = lgb.LGBMRegressor(**PARAMS).fit(core[feats], y)

    joblib.dump({"model": with_weather, "features": list(X_weather.columns)}, OUT / f"lgbm_weather_h{h}.joblib")
    joblib.dump({"model": no_weather, "features": feats}, OUT / f"lgbm_noweather_h{h}.joblib")
    meta["rows"][str(h)] = {"training_rows": int(len(core)), "first": str(core.index.min()), "last": str(core.index.max())}
    print(f"h={h}: trained on {len(core)} rows ({core.index.min().date()} to {core.index.max().date()})")

    top = pd.Series(with_weather.feature_importances_, index=X_weather.columns).sort_values(ascending=False).head(5)
    print("   most used inputs:", ", ".join(top.index))

(OUT / "model_info.json").write_text(json.dumps(meta, indent=2))

# Load check: reload the saved models and predict for the latest complete row
print("\nReload check (latest complete row, 24 h model):")
core = build(df, 24).dropna()
last = core.iloc[[-1]]
for name in ["noweather", "weather"]:
    bundle = joblib.load(OUT / f"lgbm_{name}_h24.joblib")
    if name == "weather":
        fw_row = df[om_cols].shift(-24).add_prefix("fw_").reindex(last.index)
        X = last.drop(columns="target").join(fw_row)[bundle["features"]]
    else:
        X = last[bundle["features"]]
    print(f"  {name}: predicts {bundle['model'].predict(X)[0]:.0f} ug/m3 for {last.index[0] + pd.Timedelta(hours=24)} (actual {last['target'].iloc[0]:.0f})")
print("\nSaved to", OUT.resolve())
