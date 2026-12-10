import sys
import numpy as np
import pandas as pd

if len(sys.argv) != 2:
    raise SystemExit("Usage: python src/impute_experiment.py <validated_pollution_csv>")

df = pd.read_csv(sys.argv[1], index_col="timestamp", parse_dates=True)
pm = df["pm25"].astype(float)
rng = np.random.default_rng(42)
GAP_LENGTHS = [1, 2, 3, 6, 12, 24, 48, 72, 120, 168, 235]
TRIALS = 150

def fill_linear(s):
    return s.interpolate(limit_area="inside")

def fill_forward(s):
    return s.ffill()

def fill_seasonal_naive(s):
    out = s.copy()

    for _ in range((max(GAP_LENGTHS) + 23) // 24):
        out = out.fillna(out.shift(24))
       
    return out

def fill_hour_mean(s):
    # Retrospective reconstruction benchmark; uses the whole observed series.
    # Do not interpret as a real-time, leakage-free deployment method.
    keys = [s.index.month, s.index.hour]
    return s.fillna(s.groupby(keys).transform("mean"))

methods = {
    "linear": fill_linear,
    "forward_fill": fill_forward,
    "seasonal_naive_24h": fill_seasonal_naive,
    "hour_month_mean_offline": fill_hour_mean,
}
valid = pm.notna().to_numpy()
rows = []

for length in GAP_LENGTHS:
    candidates = [
    i for i in range(24, len(pm) - length)
    if valid[i-24:i+length+1].all()
]
    if not candidates:
        print(f"No valid test windows for gap length {length}; skipped.")
        continue
    starts = rng.choice(candidates, size=min(TRIALS, len(candidates)), replace=False)
    errors = {name: [] for name in methods}
    for start in starts:
        masked = pm.copy()
        masked.iloc[start:start+length] = np.nan
        truth = pm.iloc[start:start+length].to_numpy()
        for name, fn in methods.items():
            estimate = fn(masked).iloc[start:start+length].to_numpy()
            if np.isfinite(estimate).all():
                errors[name].append(np.mean(np.abs(estimate-truth)))
    row = {"gap_hours": length}
    for name in methods:
        row[name] = float(np.mean(errors[name])) if errors[name] else np.nan
        row[f"{name}_n"] = len(errors[name])
    rows.append(row)

result = pd.DataFrame(rows).set_index("gap_hours").round(2)
print("Mean reconstruction MAE (µg/m³); lower is better:")
print(result.to_string())
print("\nNote: this is a random-gap reconstruction experiment, not a forecast.")
