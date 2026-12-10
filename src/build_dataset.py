import sys
from pathlib import Path
import pandas as pd

if len(sys.argv) != 4:
    raise SystemExit("Usage: python src/build_dataset.py <pollution_csv> <weather_csv> <out_csv>")

pollution = pd.read_csv(sys.argv[1], index_col="timestamp", parse_dates=True)
weather = pd.read_csv(sys.argv[2], index_col="timestamp", parse_dates=True)

if pollution.index.has_duplicates or weather.index.has_duplicates:
    raise SystemExit("Duplicate timestamps found; resolve them before joining.")

data = pollution.join(weather, how="left")
out_path = Path(sys.argv[3])
out_path.parent.mkdir(parents=True, exist_ok=True)
data.to_csv(out_path)

weather_col = "om_temperature_2m"
if weather_col not in data:
    raise SystemExit(f"Expected weather column {weather_col!r} is missing.")
print("Rows:", len(data), "| columns:", data.shape[1])
print("Rows without matching temperature data:", int(data[weather_col].isna().sum()))
print("Saved:", out_path)
