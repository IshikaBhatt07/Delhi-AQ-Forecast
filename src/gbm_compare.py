import sys
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import build

warnings.filterwarnings("ignore")

if len(sys.argv) < 2:
    sys.exit("Usage: python src/gbm_compare.py <dataset_csv> [horizon ...]   e.g. 24 48 72")

horizons = [int(h) for h in sys.argv[2:]] or [24, 48, 72]

# Same time-based split as baselines.py
TRAIN_END = "2025-09-30"
VAL_START, VAL_END = "2025-10-01", "2025-12-31"
TEST_START = "2026-01-01"

df = pd.read_csv(sys.argv[1], index_col="timestamp", parse_dates=True)
raw = df["pm25"].astype(float)


def gap_length(s):
    """For every missing hour, the length of the gap it belongs to (0 where observed)."""
    miss = s.isna()
    run_id = (miss != miss.shift()).cumsum()
    return miss.groupby(run_id).transform("sum").where(miss, 0)


GAPLEN = gap_length(raw)


def fill_linear(max_len):
    filled = raw.interpolate(limit_area="inside")
    filled[(GAPLEN > max_len)] = np.nan   # long gaps are left empty, not invented
    return filled


def imputer_inputs():
    X = pd.DataFrame(index=df.index)
    for col in ["pm10", "no2", "co", "o3"]:
        if col in df:
            X[col] = df[col]
    for col in df.columns:
        if col.startswith("om_"):
            X[col] = df[col]
    X["hour_sin"] = np.sin(2 * np.pi * df.index.hour / 24)
    X["hour_cos"] = np.cos(2 * np.pi * df.index.hour / 24)
    X["month_sin"] = np.sin(2 * np.pi * df.index.month / 12)
    X["month_cos"] = np.cos(2 * np.pi * df.index.month / 12)
    return X


def fill_model(max_len):
    """Fill gaps up to max_len hours with a model that sees the other pollutants,
    the weather and the time of day. It is trained on the training period only."""
    X = imputer_inputs()
    train_rows = (X.index <= TRAIN_END) & raw.notna().to_numpy()
    imputer = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, random_state=42)
    imputer.fit(X[train_rows], raw[train_rows])
    filled = raw.copy()
    todo = (GAPLEN > 0) & (GAPLEN <= max_len)
    filled[todo] = imputer.predict(X[todo])
    return filled


STRATEGIES = {
    "A  linear up to 3 h (current)": raw,
    "B  linear up to 12 h": fill_linear(12),
    "C  model-imputed up to 24 h": fill_model(24),
}

for h in horizons:
    target = raw.shift(-h)           # the evaluation target is always the REAL value
    frames = {}
    for name, series in STRATEGIES.items():
        d = df.copy()
        d["pm25"] = series
        f = build(d, h)
        f["target"] = target
        frames[name] = f.dropna()

    # Score every strategy on exactly the same test and validation rows
    common_val = None
    common_test = None
    for f in frames.values():
        v = f.loc[VAL_START:VAL_END].index
        t = f.loc[TEST_START:].index
        common_val = v if common_val is None else common_val.intersection(v)
        common_test = t if common_test is None else common_test.intersection(t)

    print(f"\n=== Horizon {h} h | rows scored: validation {len(common_val)}, test {len(common_test)}")
    rows = []
    for name, f in frames.items():
        train = f.loc[:TRAIN_END]
        val_all = f.loc[VAL_START:VAL_END]
        feats = [c for c in f.columns if c != "target"]

        model = lgb.LGBMRegressor(
            n_estimators=1500, learning_rate=0.03, num_leaves=15, min_child_samples=40,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1,
        )
        model.fit(
            train[feats], train["target"],
            eval_set=[(val_all[feats], val_all["target"])],
            eval_metric="l1",
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )

        val = f.loc[common_val]
        test = f.loc[common_test]
        for label, part in [("validation", val), ("test", test)]:
            err = part["target"] - model.predict(part[feats])
            rows.append({"strategy": "LightGBM " + name[:1], "set": label, "train_rows": len(train),
                         "MAE": err.abs().mean(), "RMSE": np.sqrt((err ** 2).mean())})

    # Reference scores on the same rows (strategy A features)
    fa = frames["A  linear up to 3 h (current)"]
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    feats = [c for c in fa.columns if c != "target"]
    ridge.fit(fa.loc[:TRAIN_END][feats], fa.loc[:TRAIN_END]["target"])
    for label, idx in [("validation", common_val), ("test", common_test)]:
        part = fa.loc[idx]
        for nm, pred in [("reference: persistence", part["pm25_now"]),
                         ("reference: Ridge", ridge.predict(part[feats]))]:
            err = part["target"] - pred
            rows.append({"strategy": nm, "set": label, "train_rows": len(fa.loc[:TRAIN_END]),
                         "MAE": err.abs().mean(), "RMSE": np.sqrt((err ** 2).mean())})

    out = pd.DataFrame(rows)
    out[["MAE", "RMSE"]] = out[["MAE", "RMSE"]].round(1)
    print(out.sort_values(["set", "MAE"], ascending=[False, True]).to_string(index=False))

print("\nLightGBM A = filled up to 3 h (current), B = linear up to 12 h, C = model-imputed up to 24 h.")
print("MAE and RMSE are in ug/m3. Lower is better.")
