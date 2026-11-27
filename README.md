# Product Demand Forecasting

Machine Learning-Based Product Demand Forecasting
and Inventory Planning System.

## Dataset
UCI Online Retail II
https://archive.ics.uci.edu/dataset/502/online+retail+ii

## Machine Learning Models
- Linear Regression
- Random Forest
- XGBoost

## Best Model
Random Forest

## Test Metrics
- MAE: 205.93
- RMSE: 388.07
- MAPE: 625.20% (non-zero actual sales)

## Run with Docker

docker build -t product-demand-api .
docker run -p 8001:8000 product-demand-api

## API Endpoints
- GET /
- POST /predict
- GET /metrics
- GET /products

## Swagger
http://localhost:8001/docs

## Limitations
Historical sales data from 2009-2011.
Forecast accuracy requires further improvement.