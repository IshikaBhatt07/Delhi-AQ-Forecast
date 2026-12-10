import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from features import build

if len(sys.argv) not in (2, 3):
    raise SystemExit("Usage: python src/baselines.py <dataset_csv> [horizon_hours]")

horizon = int(sys.argv[2]) if len(sys.argv) == 3 else 24
df = pd.read_csv(sys.argv[1], index_col="timestamp", parse_dates=True)
data = build(df, horizon)

# Keep the same complete rows for every benchmark; split chronologically.
data = data.dropna()
train = data.loc[:"2025-09-30"]
val = data.loc["2025-10-01":"2025-12-31"]
test = data.loc["2026-01-01":]
if min(len(train), len(val), len(test)) == 0:
    raise SystemExit(
        f"Empty split: train={len(train)}, validation={len(val)}, test={len(test)}. "
        "Check the date coverage."
    )

feature_cols = [c for c in data.columns if c != "target"]
model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
model.fit(train[feature_cols], train["target"])

def score(name, part, prediction):
    error = part["target"].to_numpy() - np.asarray(prediction)
    return {"set": name, "MAE": np.mean(np.abs(error)), "RMSE": np.sqrt(np.mean(error**2))}

rows = []
for split_name, part in [("validation", val), ("test", test)]:
    rows.append(score(f"{split_name}: persistence", part, part["pm25_now"]))
    rows.append(score(f"{split_name}: 24h rolling mean", part, part["pm25_roll24"]))
    rows.append(score(f"{split_name}: Ridge", part, model.predict(part[feature_cols])))

print(f"Horizon: {horizon} hour(s)")
print(f"Rows: train={len(train)}, validation={len(val)}, test={len(test)}")
print(pd.DataFrame(rows).round(2).to_string(index=False))
print("MAE/RMSE are in µg/m³; lower is better.")
