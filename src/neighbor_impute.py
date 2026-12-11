import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

warnings.filterwarnings("ignore")

if len(sys.argv) < 4:
    sys.exit("Usage: python src/neighbor_impute.py <dataset_csv> <punjabi_bagh_csv> <chandni_chowk_csv>")

TRAIN_END = "2025-09-30"
TEST_START = "2026-01-01"
GAP_LENGTHS = [1, 3, 6, 12, 24, 48]
TRIALS = 150

av = pd.read_csv(sys.argv[1], index_col="timestamp", parse_dates=True)
pb = pd.read_csv(sys.argv[2], index_col="timestamp", parse_dates=True).reindex(av.index)
cc = pd.read_csv(sys.argv[3], index_col="timestamp", parse_dates=True).reindex(av.index)
pm = av["pm25"].astype(float)

# How often are the neighbours available when Anand Vihar is missing?
miss = pm.isna()
print(f"Anand Vihar PM2.5 missing hours: {int(miss.sum())}")
print(f"  Punjabi Bagh has a value in {pb['pm25'][miss].notna().mean() * 100:.0f}% of them")
print(f"  Chandni Chowk has a value in {cc['pm25'][miss].notna().mean() * 100:.0f}% of them")
either = (pb["pm25"].notna() | cc["pm25"].notna())[miss].mean() * 100
print(f"  At least one neighbour has a value in {either:.0f}% of them")

# Inputs for the neighbour model. None of them is Anand Vihar's own PM2.5.
X = pd.DataFrame(index=av.index)
X["pb_pm25"], X["cc_pm25"] = pb["pm25"], cc["pm25"]
X["pb_pm10"], X["cc_pm10"] = pb.get("pm10"), cc.get("pm10")
X["av_pm10"], X["av_no2"] = av.get("pm10"), av.get("no2")
for col in av.columns:
    if col.startswith("om_"):
        X[col] = av[col]
X["hour_sin"] = np.sin(2 * np.pi * av.index.hour / 24)
X["hour_cos"] = np.cos(2 * np.pi * av.index.hour / 24)
X["month_sin"] = np.sin(2 * np.pi * av.index.month / 12)
X["month_cos"] = np.cos(2 * np.pi * av.index.month / 12)

train_rows = (X.index <= TRAIN_END) & pm.notna().to_numpy()
model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, random_state=42)
model.fit(X[train_rows], pm[train_rows])
model_pred = pd.Series(model.predict(X), index=X.index)   # does not depend on any masked value

rng = np.random.default_rng(42)
values = pm.to_numpy()
valid = pm.notna().to_numpy()
test_start_pos = int(np.searchsorted(pm.index, pd.Timestamp(TEST_START)))

rows = []
for L in GAP_LENGTHS:
    ok = [i for i in range(max(test_start_pos, 1), len(pm) - L - 1) if valid[i - 1 : i + L + 1].all()]
    starts = rng.choice(ok, size=min(TRIALS, len(ok)), replace=False)
    err = {"linear": [], "neighbour_model": [], "average_of_both": []}
    for i in starts:
        truth = values[i : i + L]
        a, b = values[i - 1], values[i + L]
        lin = a + (b - a) * (np.arange(1, L + 1) / (L + 1))
        mod = model_pred.iloc[i : i + L].to_numpy()
        err["linear"].append(np.mean(np.abs(lin - truth)))
        err["neighbour_model"].append(np.mean(np.abs(mod - truth)))
        err["average_of_both"].append(np.mean(np.abs((lin + mod) / 2 - truth)))
    row = {"gap_hours": L}
    row.update({k: round(float(np.mean(v)), 1) for k, v in err.items()})
    rows.append(row)

print("\nMean error (MAE, ug/m3) when Anand Vihar PM2.5 is hidden in 2026 and rebuilt:")
print(pd.DataFrame(rows).set_index("gap_hours").to_string())
print("\nLower is better. The neighbour model was trained on data up to Sep 2025 only.")
