import pandas as pd
from pathlib import Path

FILES = sorted(Path("data/raw").glob("Raw_Data_*.csv"))
if not FILES:
    raise SystemExit("No Raw_Data_*.csv files found in data/raw/")

for file in FILES:
    df = pd.read_csv(file)
    ts = pd.to_datetime(df["Timestamp"], errors="coerce")
    valid = ts.dropna()
    pm = pd.to_numeric(df["PM2.5 (µg/m³)"], errors="coerce")
    expected = pd.date_range(valid.min(), valid.max(), freq="h") if len(valid) else []

    print("\n" + "=" * 65)
    print(file.name)
    print("=" * 65)
    print("Rows:", len(df))
    print("Columns:", len(df.columns))
    print("Invalid timestamps:", int(ts.isna().sum()))
    print("First timestamp:", valid.min() if len(valid) else "N/A")
    print("Last timestamp:", valid.max() if len(valid) else "N/A")
    print("Duplicate timestamps:", int(valid.duplicated().sum()))
    print("Missing hourly timestamps:", len(expected.difference(valid)) if len(valid) else "N/A")
    print("Missing PM2.5:", int(pm.isna().sum()))
    print("PM2.5 missing (%):", round(pm.isna().mean() * 100, 2))
    print("Entirely empty columns:", df.columns[df.isna().all()].tolist())
