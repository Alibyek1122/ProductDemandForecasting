from pathlib import Path
import json

import joblib
import pandas as pd
import mlflow
import mlflow.sklearn

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"

# 1. Connect to MLflow server
mlflow.set_tracking_uri("http://127.0.0.1:5001")

# 2. Create experiment
mlflow.set_experiment("Product Demand Forecasting")

# 3. Load trained model
model = joblib.load(MODEL_DIR / "model.joblib")

with open(MODEL_DIR / "metrics.json") as f:
    metadata = json.load(f)

# 4. Prepare input example
df = pd.read_csv(DATA_DIR / "features.csv")

input_example = df[metadata["features"]].head(5)

# 5. Start experiment run
with mlflow.start_run(run_name="Random Forest") as run:

    # Log model parameters
    mlflow.log_params(model.get_params())

    mlflow.log_param("model_name", metadata["best_model"])
    mlflow.log_param("dataset", "UCI Online Retail II")
    mlflow.log_param("products", 100)
    mlflow.log_param("forecast_period", "1 week")
    mlflow.log_param("data_split", "60/20/20 chronological")

    # Log evaluation metrics
    for name, value in metadata["test_metrics"].items():
        if value is not None:
            mlflow.log_metric(f"test_{name}", value)

    # Evaluation provenance
    mlflow.set_tag(
        "evaluation",
        "Test metrics measured before final refit"
    )

    mlflow.set_tag("task", "SIS-3")
    mlflow.set_tag("problem_type", "Regression")

    # Log artifacts
    mlflow.log_artifact(
        str(MODEL_DIR / "model.joblib")
    )

    mlflow.log_artifact(
        str(MODEL_DIR / "metrics.json")
    )

    mlflow.log_artifact(
        str(MODEL_DIR / "model_comparison.csv")
    )

    # Log MLflow model
    model_info = mlflow.sklearn.log_model(
        sk_model=model,
        name="demand_model",
        input_example=input_example,
        skops_trusted_types=["sklearn.tree._tree.Tree"]
    )

    # Register model
    registered_model = mlflow.register_model(
        model_uri=model_info.model_uri,
        name="ProductDemandForecastingModel"
    )

    print("------------------------------")
    print("Experiment: Product Demand Forecasting")
    print("Run ID:", run.info.run_id)
    print("Model:", metadata["best_model"])
    print("Registered name:", registered_model.name)
    print("Model version:", registered_model.version)
    print("------------------------------")
    print("MLflow integration completed successfully!")