
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


# 1. Load the combined dataset
path = "data/processed/aq_2024_2026_combined.csv"

df = pd.read_csv(
    path,
    index_col="timestamp",
    parse_dates=True
)

# 2. Select target and companion variables
features = ["pm10", "no2", "temp_c", "rh_pct", "ws_ms"]

data = df[["pm25"] + features].dropna().copy()

# 3. Create calendar features
data["hour_sin"] = np.sin(2 * np.pi * data.index.hour / 24)
data["hour_cos"] = np.cos(2 * np.pi * data.index.hour / 24)

data["month_sin"] = np.sin(2 * np.pi * data.index.month / 12)
data["month_cos"] = np.cos(2 * np.pi * data.index.month / 12)

data["day_sin"] = np.sin(2 * np.pi * data.index.dayofweek / 7)
data["day_cos"] = np.cos(2 * np.pi * data.index.dayofweek / 7)

model_features = features + [
    "hour_sin", "hour_cos",
    "month_sin", "month_cos",
    "day_sin", "day_cos"
]

# 4. Chronological train-test split
train = data.loc[data.index < "2026-01-01"]
test = data.loc[data.index >= "2026-01-01"]

X_train = train[model_features]
y_train = train["pm25"]

X_test = test[model_features]
y_test = test["pm25"]

# 5. Artificially hide 20% of test PM2.5 observations
rng = np.random.default_rng(42)

masked_indices = rng.choice(
    len(test),
    size=int(len(test) * 0.20),
    replace=False
)

X_eval = X_test.iloc[masked_indices]
y_eval = y_test.iloc[masked_indices]

print("Training observations:", len(X_train))
print("Testing observations:", len(X_test))
print("Artificially masked observations:", len(X_eval))

# 6. Define models
models = {
    "Median baseline": None,

    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ),

    "HistGradientBoosting": HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.08,
        max_leaf_nodes=31,
        random_state=42
    )
}

# 7. Train and evaluate
results = []

for name, model in models.items():

    if model is None:
        predictions = np.full(
            len(y_eval),
            y_train.median()
        )

    else:
        model.fit(X_train, y_train)
        predictions = model.predict(X_eval)

    mae = mean_absolute_error(y_eval, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_eval, predictions)
    )

    results.append({
        "Model": name,
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2)
    })

# 8. Display results
results_df = pd.DataFrame(results)

print("\nMultivariate Imputation Results:")
print(results_df.to_string(index=False))
