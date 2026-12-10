import sys
from pathlib import Path
import pandas as pd

if len(sys.argv) != 3:
    raise SystemExit("Usage: python src/clean_data.py <raw_csv> <clean_csv>")

raw_path, out_path = Path(sys.argv[1]), Path(sys.argv[2])
df = pd.read_csv(raw_path)

# CPCB column labels include units, so map using the part before " (".
NAMES = {
    "Timestamp": "timestamp", "PM2.5": "pm25", "PM10": "pm10",
    "NO": "no", "NO2": "no2", "NOx": "nox", "NH3": "nh3",
    "SO2": "so2", "CO": "co", "Ozone": "o3",
    "Benzene": "benzene", "Toluene": "toluene",
    "Xylene": "xylene", "O Xylene": "o_xylene",
    "Eth-Benzene": "eth_benzene", "MP-Xylene": "mp_xylene",
    "AT": "temp_c", "RH": "rh_pct", "WS": "ws_ms", "WD": "wd_deg",
    "RF": "rainfall_mm", "TOT-RF": "total_rainfall_mm",
    "SR": "solar_wm2", "BP": "bp_mmhg", "VWS": "vertical_ws_ms",
}
renamed = {}
for col in df.columns:
    base = col.split(" (")[0].strip()
    renamed[col] = NAMES.get(base, base.lower().replace(" ", "_"))
df = df.rename(columns=renamed)

if "timestamp" not in df or "pm25" not in df:
    raise SystemExit("Required CPCB columns Timestamp and PM2.5 were not found. Check CSV headers.")

df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
bad_ts = int(df["timestamp"].isna().sum())
df = df.dropna(subset=["timestamp"]).sort_values("timestamp")
duplicates = int(df["timestamp"].duplicated().sum())
df = df.drop_duplicates("timestamp", keep="first").set_index("timestamp")

# Convert all measurement columns to numeric; preserve missing readings as NaN.
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

empty = df.columns[df.isna().all()].tolist()
df = df.drop(columns=empty)

full_index = pd.date_range(df.index.min(), df.index.max(), freq="h", name="timestamp")
added_hours = len(full_index.difference(df.index))
df = df.reindex(full_index)

out_path.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out_path)

print("Input:", raw_path)
print("Range:", df.index.min(), "to", df.index.max())
print("Rows after hourly reindex:", len(df))
print("Invalid timestamps removed:", bad_ts)
print("Duplicate timestamps removed:", duplicates)
print("Missing hours inserted:", added_hours)
print("Entirely empty columns dropped:", empty)
print("PM2.5 missing:", int(df["pm25"].isna().sum()),
      f"({df['pm25'].isna().mean() * 100:.2f}%)")
print("PM2.5 summary:")
print(df["pm25"].describe().round(2).to_string())
print("Saved:", out_path)
