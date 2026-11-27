from pathlib import Path
import json
import pandas as pd
import numpy as np
import joblib

from sklearn.base import clone
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

# 1. Load dataset
df = pd.read_csv(
    DATA_DIR / "features.csv",
    parse_dates=["Week"],
    dtype={"StockCode": str}
)

df = df.sort_values("Week")

# 2. Features and target
FEATURES = [
    "Lag_1",
    "Lag_2",
    "Lag_3",
    "Lag_4",
    "Rolling_Mean_4",
    "Month",
    "WeekOfYear"
]

TARGET = "Quantity"

# 3. Chronological split
weeks = sorted(df["Week"].unique())

train_end = weeks[int(len(weeks) * 0.6)]
val_end = weeks[int(len(weeks) * 0.8)]

train = df[df["Week"] < train_end]

val = df[
    (df["Week"] >= train_end) &
    (df["Week"] < val_end)
]

test = df[df["Week"] >= val_end]

X_train = train[FEATURES]
y_train = train[TARGET]

X_val = val[FEATURES]
y_val = val[TARGET]

X_test = test[FEATURES]
y_test = test[TARGET]

print("Training rows:", len(train))
print("Validation rows:", len(val))
print("Testing rows:", len(test))

# 4. Define models
models = {
    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        max_depth=12,
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        random_state=42,
        n_jobs=4,
        objective="reg:squarederror"
    )
}

# 5. Evaluation function
def evaluate(y_true, predictions):
    predictions = np.maximum(predictions, 0)

    mae = mean_absolute_error(y_true, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_true, predictions)
    )

    actual = np.asarray(y_true)
    mask = actual != 0

    mape = None

    if mask.any():
        mape = float(np.mean(
            np.abs(
                (actual[mask] - predictions[mask])
                / actual[mask]
            )
        ) * 100)

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "MAPE": mape
    }

# 6. Train and compare models
results = []

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    metrics = evaluate(y_val, predictions)

    results.append({
        "Model": name,
        **metrics
    })

    print(metrics)

# 7. Select best model
results_df = pd.DataFrame(results)
results_df = results_df.sort_values("MAE")

best_name = results_df.iloc[0]["Model"]

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))

print("\nBest model:", best_name)

# 8. Final test evaluation
best_model = clone(models[best_name])

train_val = pd.concat([train, val])

best_model.fit(
    train_val[FEATURES],
    train_val[TARGET]
)

test_predictions = best_model.predict(X_test)

test_metrics = evaluate(
    y_test,
    test_predictions
)

print("\nTEST METRICS")
print(test_metrics)

# 9. Retrain using all historical data
best_model.fit(
    df[FEATURES],
    df[TARGET]
)

# 10. Save trained model
joblib.dump(
    best_model,
    MODEL_DIR / "model.joblib"
)

results_df.to_csv(
    MODEL_DIR / "model_comparison.csv",
    index=False
)

with open(MODEL_DIR / "metrics.json", "w") as f:
    json.dump({
        "best_model": best_name,
        "features": FEATURES,
        "test_metrics": test_metrics
    }, f, indent=4)

print("\nModel saved successfully!")
print("Training completed successfully!")