from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

print("Loading cleaned dataset...")

df = pd.read_csv(
    DATA_DIR / "cleaned_sales.csv",
    dtype={"StockCode": str},
    parse_dates=["InvoiceDate"]
)

# 1. Keep standard product codes
df = df[
    df["StockCode"].str.fullmatch(
        r"\d{5}[A-Za-z]*", na=False
    )
].copy()

# 2. Calculate weekly sales
df["Week"] = (
    df["InvoiceDate"].dt.normalize()
    - pd.to_timedelta(
        df["InvoiceDate"].dt.dayofweek,
        unit="D"
    )
)

weekly = df.groupby(
    ["StockCode", "Week"],
    as_index=False
)["Quantity"].sum()

# 3. Exclude incomplete boundary weeks
first_week = weekly["Week"].min() + pd.Timedelta(weeks=1)
last_week = weekly["Week"].max() - pd.Timedelta(weeks=1)

weekly = weekly[
    weekly["Week"].between(first_week, last_week)
].copy()

weeks = pd.date_range(
    first_week, last_week, freq="W-MON"
)

# 4. Select top 100 products using early history
cutoff = weeks[int(len(weeks) * 0.6)]

top_products = (
    weekly[weekly["Week"] < cutoff]
    .groupby("StockCode")["Quantity"]
    .sum()
    .nlargest(100)
    .index
)

weekly = weekly[
    weekly["StockCode"].isin(top_products)
].copy()

# 5. Include weeks without recorded sales
next_week = last_week + pd.Timedelta(weeks=1)

all_weeks = pd.date_range(
    first_week, next_week, freq="W-MON"
)

panel = pd.MultiIndex.from_product(
    [top_products, all_weeks],
    names=["StockCode", "Week"]
).to_frame(index=False)

first_sale = weekly.groupby("StockCode")["Week"].min()

panel = panel.merge(
    weekly,
    on=["StockCode", "Week"],
    how="left"
)

panel = panel[
    panel["Week"] >= panel["StockCode"].map(first_sale)
].copy()

panel["Quantity"] = panel["Quantity"].fillna(0)

panel.loc[
    panel["Week"] == next_week, "Quantity"
] = float("nan")

panel = panel.sort_values(
    ["StockCode", "Week"]
)

# 6. Create lag features
grouped = panel.groupby("StockCode")["Quantity"]

panel["Lag_1"] = grouped.shift(1)
panel["Lag_2"] = grouped.shift(2)
panel["Lag_3"] = grouped.shift(3)
panel["Lag_4"] = grouped.shift(4)

# 7. Rolling average
panel["Rolling_Mean_4"] = grouped.transform(
    lambda x: x.shift(1).rolling(4).mean()
)

# 8. Calendar features
panel["Month"] = panel["Week"].dt.month

panel["WeekOfYear"] = (
    panel["Week"].dt.isocalendar().week.astype(int)
)

# 9. Remove rows without sufficient history
panel = panel.dropna(subset=[
    "Lag_1",
    "Lag_2",
    "Lag_3",
    "Lag_4",
    "Rolling_Mean_4"
])

# 10. Separate training and future data
features = panel[
    panel["Week"] <= last_week
].copy()

future = panel[
    panel["Week"] == next_week
].drop(columns=["Quantity"])

# 11. Save results
features.to_csv(
    DATA_DIR / "features.csv",
    index=False
)

future.to_csv(
    DATA_DIR / "forecast_inputs.csv",
    index=False
)

print("------------------------------")
print("Feature dataset:", features.shape)
print("Selected products:", features["StockCode"].nunique())
print("Forecast inputs:", future.shape)
print("Forecast week:", next_week.date())
print(features.head())
print("------------------------------")
print("Feature engineering completed successfully!")