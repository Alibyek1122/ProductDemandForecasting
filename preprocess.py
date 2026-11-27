from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

# 1. Load dataset
print("Loading dataset...")

sheets = pd.read_excel(
    DATA_DIR / "online_retail_II.xlsx",
    sheet_name=None
)

df = pd.concat(sheets.values(), ignore_index=True)

print("Original dataset:", df.shape)

# 2. Rename columns
df = df.rename(columns={
    "Invoice": "InvoiceNo",
    "Price": "UnitPrice",
    "Customer ID": "CustomerID"
})

# 3. Remove missing values
df = df.dropna(subset=[
    "InvoiceNo",
    "StockCode",
    "Description",
    "InvoiceDate",
    "Quantity",
    "UnitPrice"
])

# 4. Remove cancelled orders
df = df[
    ~df["InvoiceNo"].astype(str).str.upper().str.startswith("C")
]

# 5. Remove invalid sales
df = df[
    (df["Quantity"] > 0) &
    (df["UnitPrice"] > 0)
].copy()

# 6. Standardize product codes
df["StockCode"] = df["StockCode"].astype(str).str.strip()
df["Description"] = df["Description"].astype(str).str.strip()

# 7. Convert dates
df["InvoiceDate"] = pd.to_datetime(
    df["InvoiceDate"],
    errors="coerce"
)

df = df.dropna(subset=["InvoiceDate"])

# 8. Calculate revenue
df["Revenue"] = df["Quantity"] * df["UnitPrice"]

# 9. Sort by date
df = df.sort_values("InvoiceDate")

# 10. Save cleaned dataset
df.to_csv(
    DATA_DIR / "cleaned_sales.csv",
    index=False
)

# 11. Display results
print("------------------------------")
print("Cleaned dataset:", df.shape)
print("Unique products:", df["StockCode"].nunique())
print("Total units sold:", df["Quantity"].sum())
print("Start date:", df["InvoiceDate"].min())
print("End date:", df["InvoiceDate"].max())
print("------------------------------")
print("Data cleaning completed successfully!")