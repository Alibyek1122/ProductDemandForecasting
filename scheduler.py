import schedule
import time

from batch_predict import run_batch_prediction


# Execute batch prediction safely
def job():
    try:
        run_batch_prediction()

    except Exception as error:
        print(f"Batch prediction failed: {error}")


# Run automatically every 5 minutes
schedule.every(5).minutes.do(job)


if __name__ == "__main__":

    print("Scheduler started.")
    print("Batch prediction runs every 5 minutes.")
    print("Press Ctrl+C to stop.")

    # Run immediately after starting
    job()

    # Keep scheduler running
    try:
        while True:
            schedule.run_pending()
            time.sleep(1)

    except KeyboardInterrupt:
        print("\nScheduler stopped.")