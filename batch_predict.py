import sqlite3
import joblib
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "predictions.db"
MODEL_PATH = BASE_DIR / "models" / "model.joblib"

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


def run_batch_prediction():

    print("\nStarting batch prediction...")

    # Load trained ML model
    model = joblib.load(MODEL_PATH)

    print("Model loaded successfully.")

    # Connect to database
    conn = sqlite3.connect(DB_PATH)

    try:
        conn.execute("PRAGMA foreign_keys = ON")

        # Read input data from database
        df = pd.read_sql_query(
            "SELECT * FROM input_data ORDER BY id",
            conn
        )

        if df.empty:
            print("No input data found.")
            return

        print(f"Input records: {len(df)}")

        # Select model features
        X = df[FEATURES]

        # Generate predictions
        predictions = model.predict(X)

        # Prediction timestamp (UTC)
        timestamp = datetime.now(
            timezone.utc
        ).isoformat(timespec="seconds")

        # Prepare prediction records
        records = [
            (int(input_id), float(prediction), timestamp)
            for input_id, prediction in zip(
                df["id"], predictions
            )
        ]

        # Save predictions to database
        conn.executemany("""
            INSERT INTO predictions (
                input_id,
                prediction,
                prediction_timestamp
            )
            VALUES (?, ?, ?)
        """, records)

        conn.commit()

        print(f"Predictions saved: {len(records)}")
        print(f"Timestamp: {timestamp}")
        print("Batch prediction completed successfully!")

    except Exception:
        conn.rollback()
        raise

    finally:
        conn.close()


if __name__ == "__main__":
    run_batch_prediction()