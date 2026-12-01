import sqlite3
from pathlib import Path

import pandas as pd

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "predictions.db"
CSV_PATH = BASE_DIR / "data" / "forecast_inputs.csv"

# Model input features
FEATURES = [
    "Lag_1",
    "Lag_2",
    "Lag_3",
    "Lag_4",
    "Rolling_Mean_4",
    "Month",
    "WeekOfYear"
]

# Read CSV data
df = pd.read_csv(CSV_PATH, dtype={"StockCode": str})

# Connect to SQLite database
conn = sqlite3.connect(DB_PATH)
conn.execute("PRAGMA foreign_keys = ON")
cursor = conn.cursor()

# Create input_data table
cursor.execute("""
CREATE TABLE IF NOT EXISTS input_data (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    stock_code TEXT NOT NULL UNIQUE,
    Lag_1 REAL NOT NULL,
    Lag_2 REAL NOT NULL,
    Lag_3 REAL NOT NULL,
    Lag_4 REAL NOT NULL,
    Rolling_Mean_4 REAL NOT NULL,
    Month INTEGER NOT NULL,
    WeekOfYear INTEGER NOT NULL
)
""")

# Create predictions table
cursor.execute("""
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    input_id INTEGER NOT NULL,
    prediction REAL NOT NULL,
    prediction_timestamp TEXT NOT NULL,
    FOREIGN KEY (input_id) REFERENCES input_data(id)
)
""")

# Insert input data into database
rows = df[["StockCode"] + FEATURES].itertuples(
    index=False,
    name=None
)

cursor.executemany("""
INSERT INTO input_data (
    stock_code,
    Lag_1,
    Lag_2,
    Lag_3,
    Lag_4,
    Rolling_Mean_4,
    Month,
    WeekOfYear
)
VALUES (?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(stock_code) DO UPDATE SET
    Lag_1 = excluded.Lag_1,
    Lag_2 = excluded.Lag_2,
    Lag_3 = excluded.Lag_3,
    Lag_4 = excluded.Lag_4,
    Rolling_Mean_4 = excluded.Rolling_Mean_4,
    Month = excluded.Month,
    WeekOfYear = excluded.WeekOfYear
""", rows)

conn.commit()

# Check inserted records
cursor.execute("SELECT COUNT(*) FROM input_data")
count = cursor.fetchone()[0]

print("Database created successfully!")
print("Tables: input_data, predictions")
print(f"Input records: {count}")

conn.close()