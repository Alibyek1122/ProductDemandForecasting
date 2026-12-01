# Product Demand Forecasting and Inventory Planning System

## 1. Project Overview

This project is a machine learning-based system designed
to forecast weekly product sales and support inventory
planning for online retail businesses.

The project combines Practical Task 6 and SIS-3.

## 2. Project Objectives

- Analyze historical retail transactions.
- Predict weekly product demand.
- Compare machine learning regression models.
- Deploy the best model using FastAPI.
- Containerize the API using Docker.
- Create an interactive Streamlit dashboard.
- Track experiments using MLflow.
- Register the trained model in MLflow Model Registry.

## 3. Technologies

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data preprocessing |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| XGBoost | Regression model |
| Joblib | Model serialization |
| FastAPI | REST API |
| Docker | Containerization |
| Streamlit | Frontend dashboard |
| Plotly | Data visualization |
| MLflow | Experiment tracking and model registry |
| SQLite | MLflow database |

## 4. Dataset

Dataset: UCI Online Retail II

Source:
https://archive.ics.uci.edu/dataset/502/online+retail+ii

| Description | Value |
|---|---:|
| Original transactions | 1,067,371 |
| Cleaned transactions | 1,041,670 |
| Unique product codes | 4,916 |
| Selected products | 100 |
| Feature dataset rows | 9,730 |
| Historical period | 2009-2011 |

## 5. Data Preprocessing

The preprocessing pipeline includes:

- Loading and combining Excel sheets.
- Removing missing values.
- Removing cancelled transactions.
- Removing invalid quantities and prices.
- Standardizing product codes.
- Calculating sales revenue.
- Sorting transactions chronologically.

## 6. Feature Engineering

The system aggregates transactions into weekly sales.

| Feature | Description |
|---|---|
| Lag_1 | Sales one week ago |
| Lag_2 | Sales two weeks ago |
| Lag_3 | Sales three weeks ago |
| Lag_4 | Sales four weeks ago |
| Rolling_Mean_4 | Average sales of the previous four weeks |
| Month | Calendar month |
| WeekOfYear | Calendar week number |

Target variable: Quantity.

Data is split chronologically into:

- Training: 60% of weeks
- Validation: 20% of weeks
- Testing: 20% of weeks

## 7. Machine Learning Models

Three regression models were trained and compared.

### Validation Results

| Model | MAE | RMSE | MAPE |
|---|---:|---:|---:|
| Random Forest | 189.65 | 338.44 | 581.85% |
| XGBoost | 197.27 | 376.94 | 649.17% |
| Linear Regression | 209.36 | 301.78 | 656.71% |

Random Forest was selected because it achieved
the lowest validation MAE.

### Test Results

| Metric | Value |
|---|---:|
| MAE | 205.93 |
| RMSE | 388.07 |
| MAPE | 625.20% |

MAPE is calculated only for non-zero actual sales.

Test metrics were measured before the final model
was refitted on all historical data.

### Model Parameters

- Model: RandomForestRegressor
- Number of trees: 100
- Maximum depth: 12
- Random state: 42
- Input features: 7
- Model file: models/model.joblib

## 8. System Architecture

```mermaid
flowchart TD
    A[UCI Online Retail II Dataset] --> B[Data Preprocessing]
    B --> C[Feature Engineering]
    C --> D[Model Training and Evaluation]
    D --> E[Saved Random Forest Model]
    D --> F[Evaluation Metrics]
    E --> G[FastAPI inside Docker]
    H[User] <--> I[Streamlit Frontend]
    I <--> G
    E --> J[MLflow Experiment Tracking]
    F --> J
    J --> K[MLflow Model Registry]
    K --> L[Model Version 1]
```

## 9. FastAPI Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | / | API health status |
| POST | /predict | Predict weekly demand |
| GET | /metrics | Model evaluation results |
| GET | /products | Available product forecast inputs |

### Example Prediction Request

```json
{
  "Lag_1": 120,
  "Lag_2": 100,
  "Lag_3": 90,
  "Lag_4": 110,
  "Rolling_Mean_4": 105,
  "Month": 12,
  "WeekOfYear": 49
}
```

### Example Prediction Response

```json
{
  "model": "Random Forest",
  "predicted_demand": 246,
  "unit": "units",
  "period": "1 week"
}
```

## 10. Streamlit Frontend

The frontend provides:

- Product selection.
- Historical weekly sales visualization.
- Recent weekly sales statistics.
- Weekly demand forecasting.
- Manual stock input.
- Recommended order quantity.
- Machine learning performance metrics.

Inventory recommendation:

Recommended Order = max(0, Predicted Demand - Current Stock)

## 11. MLflow Experiment Tracking

Experiment name:

Product Demand Forecasting

The experiment records:

- Model hyperparameters.
- Dataset information.
- Training configuration.
- MAE, RMSE and MAPE.
- Model artifacts.
- Model evaluation metadata.

### Artifacts

- model.joblib
- metrics.json
- model_comparison.csv

### Model Registry

| Property | Value |
|---|---|
| Registered model | ProductDemandForecastingModel |
| Model type | Random Forest |
| Model version | 1 |
| Experiment status | Finished |

## 12. Project Structure

```text
ProductDemandForecasting/
├── data/
│   ├── dataset.zip
│   ├── online_retail_II.xlsx
│   ├── cleaned_sales.csv
│   ├── features.csv
│   └── forecast_inputs.csv
├── models/
│   ├── model.joblib
│   ├── metrics.json
│   └── model_comparison.csv
├── preprocess.py
├── features.py
├── train.py
├── main.py
├── frontend.py
├── mlflow_tracking.py
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
└── README.md
```

Raw and cleaned datasets can be generated locally
and are excluded from GitHub.

## 13. Installation

Python version: 3.14

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
pip install xgboost openpyxl streamlit mlflow requests plotly
```

On macOS, XGBoost may require:

```bash
brew install libomp
```

## 14. Download and Prepare Dataset

```bash
mkdir -p data models

curl -L "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip" -o data/dataset.zip

unzip data/dataset.zip -d data
```

Run the data and training pipeline:

```bash
python preprocess.py
python features.py
python train.py
```

## 15. Run FastAPI Locally

```bash
python -m uvicorn main:app --reload
```

Swagger documentation:

http://localhost:8000/docs

## 16. Run with Docker

Build the Docker image:

```bash
docker build -t product-demand-api .
```

Run the container:

```bash
docker run -d --name demand-api -p 8001:8000 product-demand-api
```

Check running containers:

```bash
docker ps
```

Docker API documentation:

http://localhost:8001/docs

## 17. Run Streamlit

Keep the Docker API running on port 8001.

Open a new terminal:

```bash
source .venv/bin/activate
python -m streamlit run frontend.py
```

Frontend:

http://localhost:8501

## 18. Run MLflow

Open a new terminal:

```bash
source .venv/bin/activate
python -m mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5001
```

Open another terminal:

```bash
source .venv/bin/activate
python mlflow_tracking.py
```

MLflow dashboard:

http://localhost:5001

Each successful model registration creates a new version.

## 19. Service Ports

| Service | Port |
|---|---:|
| Local FastAPI | 8000 |
| Docker FastAPI | 8001 |
| Streamlit | 8501 |
| MLflow | 5001 |

## 20. Limitations

- Historical data covers 2009-2011.
- Forecasting is limited to 100 selected products.
- The dataset does not contain actual inventory levels.
- Supplier lead times are not available.
- High prediction errors indicate that model accuracy
  requires further improvement.
- Inventory recommendations are experimental.
- The model predicts recorded sales, which may differ
  from actual customer demand.

## 21. Future Improvements

- Improve forecasting accuracy.
- Compare models against a naive forecasting baseline.
- Add seasonal forecasting features.
- Perform hyperparameter optimization.
- Extend forecasting to more products.
- Integrate real-time sales and inventory data.
- Add automated model retraining.

## 22. Conclusion

The project demonstrates an end-to-end machine learning
workflow, including data preprocessing, feature engineering,
model training, evaluation, API deployment, containerization,
frontend development, experiment tracking and model registration.

## Author

Alibyek Molshylykh

Kazakh-British Technical University (KBTU)

Course: Machine Learning

Assignments: Practical Task 6 and SIS-3
---

## Practical Task 7 — Batch Prediction Pipeline

### Objective

Implement an automated batch prediction pipeline
for product demand forecasting.

### Technologies

- Python
- SQLite
- Pandas
- Scikit-learn
- Random Forest
- Joblib
- Schedule

### Pipeline Architecture

CSV Data → SQLite Database → Batch Prediction
→ Random Forest Model → Prediction Database

The scheduler is configured to execute the
batch prediction pipeline every 5 minutes.

### Database Tables

- input_data: stores product codes and model features.
- predictions: stores prediction results and timestamps.

### Project Files

| File | Description |
|---|---|
| init_db.py | Creates the database and imports input data |
| batch_predict.py | Generates and saves predictions |
| scheduler.py | Schedules automatic batch predictions |
| predictions.db | SQLite database generated locally |

### How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Initialize the database:

```bash
python init_db.py
```

Run batch prediction manually:

```bash
python batch_predict.py
```

Start the automatic scheduler:

```bash
python scheduler.py
```

Stop the scheduler using Ctrl+C.

### Observed Results

- Input records: 100
- Predictions per execution: 100
- Total predictions recorded during testing: 300
- Prediction history stored in SQLite
- Configured scheduling interval: 5 minutes

The predictions are based on historical retail data,
not live sales data.

