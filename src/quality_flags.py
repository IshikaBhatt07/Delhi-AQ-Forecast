
import sys
from pathlib import Path
import pandas as pd

if len(sys.argv) != 3:
    raise SystemExit(
        "Usage: python src/quality_flags.py <clean_csv> <validated_csv>"
    )

input_path = Path(sys.argv[1])
output_path = Path(sys.argv[2])

df = pd.read_csv(
    input_path,
    index_col="timestamp",
    parse_dates=True
)

# Repeated PM2.5 values are flagged for review.
# This is a heuristic, not proof of sensor failure.
PM25_MAX_REPEAT_HOURS = 12

flagged_records = []

if "pm25" in df.columns:
    s = df["pm25"]

    changed = s.ne(s.shift()) | s.isna() | s.shift().isna()
    run_id = changed.cumsum()
    run_len = s.groupby(run_id).transform("size")

    stuck = s.notna() & run_len.gt(PM25_MAX_REPEAT_HOURS)

    print(
        "PM2.5 readings flagged:",
        int(stuck.sum())
    )

    for timestamp, value in df.loc[stuck, "pm25"].items():
        flagged_records.append({
            "timestamp": timestamp,
            "column": "pm25",
            "original_value": value,
            "reason": (
                f"Repeated value for more than "
                f"{PM25_MAX_REPEAT_HOURS} consecutive hours"
            )
        })

    # Mark flagged PM2.5 readings as missing.
    df.loc[stuck, "pm25"] = float("nan")

else:
    print("PM2.5 column absent; skipped")

# CO and PM10 are retained.
# Their repeated-value runs are suspicious but not
# sufficient evidence to classify them as invalid.

for col in ["pm10", "co"]:
    if col in df.columns:
        print(f"{col}: retained; no automatic repeated-value removal")

if {"pm10", "pm25"}.issubset(df.columns):
    odd = int(
        (
            df["pm10"].notna()
            & df["pm25"].notna()
            & (df["pm10"] < df["pm25"])
        ).sum()
    )

    print(
        "PM10 < PM2.5 observations (reported, not altered):",
        odd
    )

# Save validated dataset.
output_path.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output_path)

# Save a separate anomaly report.
report_path = output_path.parent / (
    output_path.stem + "_anomalies.csv"
)

report = pd.DataFrame(
    flagged_records,
    columns=[
        "timestamp",
        "column",
        "original_value",
        "reason"
    ]
)

report.to_csv(report_path, index=False)

print(
    "PM2.5 missing after flags:",
    f"{df['pm25'].isna().mean() * 100:.2f}%"
)

print("Saved validated dataset:", output_path)
print("Saved anomaly report:", report_path)
