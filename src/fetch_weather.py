import sys
from pathlib import Path
import pandas as pd
import requests

if len(sys.argv) != 4:
    raise SystemExit("Usage: python src/fetch_weather.py <start YYYY-MM-DD> <end YYYY-MM-DD> <out_csv>")

start, end, out_path = sys.argv[1], sys.argv[2], Path(sys.argv[3])
# Approximate Anand Vihar coordinates; verify station coordinates before final analysis.
LAT, LON = 28.647, 77.316
hourly_vars = [
    "temperature_2m", "relative_humidity_2m", "dew_point_2m",
    "surface_pressure", "precipitation", "cloud_cover",
    "wind_speed_10m", "wind_direction_10m", "wind_gusts_10m",
    "shortwave_radiation",
]
params = {
    "latitude": LAT, "longitude": LON,
    "start_date": start, "end_date": end,
    "hourly": ",".join(hourly_vars),
    "wind_speed_unit": "ms",
    "timezone": "Asia/Kolkata",
}
response = requests.get(
    "https://archive-api.open-meteo.com/v1/archive",
    params=params, timeout=120
)
response.raise_for_status()
payload = response.json()
if "hourly" not in payload:
    raise SystemExit(f"Open-Meteo response did not contain hourly data: {payload}")

weather = pd.DataFrame(payload["hourly"]).rename(columns={"time": "timestamp"})
weather["timestamp"] = pd.to_datetime(weather["timestamp"])
weather = weather.set_index("timestamp").add_prefix("om_")

out_path.parent.mkdir(parents=True, exist_ok=True)
weather.to_csv(out_path)
print("Saved rows:", len(weather), "to", out_path)
print("Range:", weather.index.min(), "to", weather.index.max())
print("Missing values:", int(weather.isna().sum().sum()))
