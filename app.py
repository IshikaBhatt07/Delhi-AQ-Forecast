import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from features import build  # noqa: E402

DATA = ROOT / "app_data"
HORIZONS = [24, 48, 72]

st.set_page_config(page_title="Delhi PM2.5 Forecast", page_icon="🌫️", layout="wide")


@st.cache_data
def load_replay():
    df = pd.read_csv(DATA / "replay.csv", index_col=0, parse_dates=True)
    meta = json.load(open(DATA / "meta.json"))
    om = meta["weather_columns"]
    feats, fw_noisy = {}, {}
    for h in HORIZONS:
        feats[h] = build(df, h)
        fw = df[om].shift(-h).add_prefix("fw_")
        spread = pd.Series({"fw_" + k: v for k, v in meta["weather_spread"].items()})
        rng = np.random.default_rng(1)
        fw_noisy[h] = fw + rng.normal(0, 1, fw.shape) * spread.reindex(fw.columns).to_numpy() * meta["noise"]
    return df, meta, feats, fw_noisy


@st.cache_resource
def load_models():
    return {(k, h): joblib.load(DATA / "models" / f"{k}_h{h}.joblib") for k in ("weather", "noweather") for h in HORIZONS}


def stage(v):
    # CPCB PM2.5 bands (ug/m3). Plain lookup table: no model involved.
    for top, name in [(30, "Good"), (60, "Satisfactory"), (90, "Moderate"), (120, "Poor"), (250, "Very poor")]:
        if v <= top:
            return name
    return "Severe"


df, meta, feats, fw_noisy = load_replay()
models = load_models()

st.title("🌫️ Delhi PM2.5 forecast, 24 / 48 / 72 hours ahead")
st.caption("Anand Vihar station · LightGBM · evaluated with walk-forward testing on two clean winters")

tab1, tab2, tab3, tab4 = st.tabs(["Forecast (replay)", "Evidence", "Data quality", "About"])

with tab1:
    st.write("Pick a moment in winter 2025-26. The model only sees data up to that moment "
             "and is then compared with what really happened. These models were trained on data "
             f"up to **{meta['train_end']}**, so this period is genuinely unseen.")
    c1, c2, c3 = st.columns([2, 1, 2])
    lo, hi = pd.Timestamp(meta["replay_start"]), pd.Timestamp(meta["replay_end"]) - pd.Timedelta(days=4)
    d = c1.date_input("Date", value=pd.Timestamp("2025-11-05").date(), min_value=lo.date(), max_value=hi.date())
    hr = c2.selectbox("Hour", list(range(24)), index=18)
    use_w = c3.radio("Weather input", ["No weather forecast", "With simulated forecast weather"], horizontal=True)
    t = pd.Timestamp(d) + pd.Timedelta(hours=hr)
    st.caption("Dates are limited to Oct 2025 to Apr 2026: the only period that is both unseen by the model and recorded while the sensor was healthy.")

    if t not in df.index or pd.isna(df.loc[t, "pm25"]):
        st.warning("The sensor has no PM2.5 reading at that moment. Pick another hour.")
    else:
        rows = []
        for h in HORIZONS:
            kind = "weather" if use_w.startswith("With") else "noweather"
            b = models[(kind, h)]
            X = feats[h].loc[[t]].drop(columns="target")
            if kind == "weather":
                X = X.join(fw_noisy[h].loc[[t]])
            pred = float(b["model"].predict(X[b["features"]])[0])
            actual = df["pm25"].shift(-h).loc[t]
            rows.append({"Horizon": f"{h} h", "Forecast for": t + pd.Timedelta(hours=h), "Predicted": round(pred),
                         "Actual": None if pd.isna(actual) else round(actual), "Stage (predicted)": stage(pred),
                         "Stage (actual)": "n/a" if pd.isna(actual) else stage(actual)})
        res = pd.DataFrame(rows)
        past = df["pm25"].loc[t - pd.Timedelta(hours=48):t]
        fut = df["pm25"].loc[t:t + pd.Timedelta(hours=72)]
        fig, ax = plt.subplots(figsize=(10, 3.8))
        ax.plot(past.index, past.values, color="#1f4e79", label="Observed (model input)")
        ax.plot(fut.index, fut.values, color="#999999", label="What actually happened")
        ax.scatter(res["Forecast for"], res["Predicted"], color="#d1495b", zorder=5, s=60, label="Model forecast")
        ax.axvline(t, color="black", ls=":")
        ax.set_ylabel("PM2.5 (µg/m³)")
        ax.legend(loc="upper left")
        fig.autofmt_xdate()
        st.pyplot(fig)
        st.dataframe(res.assign(**{"Forecast for": res["Forecast for"].dt.strftime("%d %b %H:%M")}),
                     hide_index=True)
        st.caption("Stages use CPCB PM2.5 bands (Good ≤30, Satisfactory ≤60, Moderate ≤90, Poor ≤120, Very poor ≤250, Severe >250). "
                   "Official AQI uses 24-hour averages, so hourly stages are indicative only.")
        if use_w.startswith("With"):
            st.info("Simulated forecast weather = real weather plus random noise. A real forecast's errors behave differently, "
                    "so treat the weather-model gain as indicative.")

with tab2:
    st.subheader("Walk-forward results (MAE in µg/m³, lower is better)")
    st.write("Average of two clean winters (Oct-Apr 2024-25 and 2025-26). Each winter is predicted by models trained only on earlier data. "
             "Settings fixed in advance, nothing tuned on the test winters.")
    ev = pd.DataFrame({
        "Model": ["Persistence (repeat now)", "Ridge", "LightGBM (no weather)", "GRU", "Patch transformer",
                  "LightGBM + forecast weather (noise 0.5)", "LightGBM + perfect weather (upper bound)"],
        "24 h": [69.9, 60.7, 60.5, 65.7, 66.3, 57.7, 55.5],
        "48 h": [79.8, 66.4, 66.5, 70.6, 71.2, 62.1, 59.0],
        "72 h": [82.9, 67.8, 67.9, 72.4, 70.2, 63.8, 60.8],
    })
    st.dataframe(ev.style.format({c: "{:.1f}" for c in ["24 h", "48 h", "72 h"]}), hide_index=True)
    st.markdown("""
- Simple models beat persistence by **13-18%** without weather.
- Deep models (GRU, patch transformer) did **not** beat Ridge or LightGBM and were unstable between the two winters.
- Weather forecasts help, but gains shrink as forecast error grows (24 h: 8% with perfect weather, about 2% at noise 1.0).
- Gap repair using a neighbouring station cut error on long gaps by about 30%, but did not clearly improve final forecasts.
""")

    sp = DATA / "stage_eval.csv"
    if sp.exists():
        st.subheader("Decision-level scores on the unseen winter 2025-26")
        st.write("The same replay models as the Forecast tab, scored on every hour of Oct 2025 to Apr 2026 where the sensor reported. "
                 "'Stage' means the CPCB PM2.5 band. 'Bad hours caught' = of the hours when real PM2.5 was above 120 (Poor or worse), "
                 "the share the forecast also put above 120.")
        se = pd.read_csv(sp)
        fmt = {c: "{:.1f}" for c in se.columns if c not in ("Horizon", "Model", "Hours tested")}
        st.dataframe(se.style.format(fmt), hide_index=True)
        st.caption("Reading it honestly: the exact stage is right about half the time and within one stage about 87% of the time. "
                   "Winter has many high hours, so catching them is easier than it looks. Compare each model with the persistence row, not with 100%. "
                   "False alarms are not better than persistence. One winter, one station, simulated forecast weather.")

with tab3:
    st.subheader("A sensor drift we found and excluded")
    st.write("Anand Vihar and Punjabi Bagh normally read similarly (ratio 0.9 to 1.3 in clean months). "
             "From mid-2026 the Anand Vihar readings drift away from its neighbour, so training and testing "
             "use data only up to April 2026. Model scores were not used to choose this window.")
    rp = DATA / "ratio_monthly.csv"
    if rp.exists():
        r = pd.read_csv(rp, index_col=0, parse_dates=True)
        fig, ax = plt.subplots(figsize=(10, 3.6))
        ax.plot(r.index, r["ratio"], marker="o", color="#1f4e79")
        ax.axhspan(0.9, 1.3, color="#2a9d8f", alpha=0.15, label="normal agreement (0.9-1.3)")
        ax.axvline(pd.Timestamp("2026-04-30"), color="#d1495b", ls="--", label="training cutoff")
        ax.set_ylabel("Anand Vihar / Punjabi Bagh PM2.5")
        ax.legend()
        st.pyplot(fig)
    st.caption("Monthly mean ratio on hours where both stations report. PM10 also reads anomalously low from Sep 2026.")

with tab4:
    st.markdown("""
**What this is:** a PM2.5 forecaster for Anand Vihar, Delhi, 24, 48 and 72 hours ahead.

**Data:** CPCB hourly readings (2022-2026) and Open-Meteo (ERA5) weather.

**Method:** lag and rolling features, LightGBM (one model per horizon), optional forecast-weather inputs.
Evaluated with walk-forward testing on two winters.

**Limitations (read these):**
- This demo replays past winter data. It does not use live sensor data, because the live sensor is currently unreliable.
- Forecast-weather inputs are simulated here by adding noise to real weather.
- One station only. Results may not transfer to other parts of Delhi.

Code: github.com/IshikaBhatt07/Delhi-AQ-Forecast
""")
