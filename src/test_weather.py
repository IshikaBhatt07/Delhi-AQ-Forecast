from pathlib import Path

import pandas as pd
import requests

URL = "https://archive-api.open-meteo.com/v1/archive"
params = {
    "latitude": 28.61,
    "longitude": 77.21,
    "start_date": "2024-01-01",
    "end_date": "2024-01-31",
    "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,precipitation",
    "timezone": "Asia/Kolkata",
}

resp = requests.get(URL, params=params, timeout=60)
resp.raise_for_status()
df = pd.DataFrame(resp.json()["hourly"])
df["time"] = pd.to_datetime(df["time"])

out = Path("data/raw")
out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / "weather_test_jan2024.csv", index=False)

print(df.head())
print("rows:", len(df), "| missing values per column:")
print(df.isna().sum())
