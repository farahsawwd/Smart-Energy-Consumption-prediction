import pandas as pd
from pathlib import Path

# Show all columns instead of "..."
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

# =====================================
# 1. Load Dataset
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent
df = pd.read_csv(BASE_DIR / "data" / "energydata_complete.csv")

# Convert date column from string to datetime
df["date"] = pd.to_datetime(df["date"])

print("=" * 50)
print("SMART ENERGY PROJECT - DATA INSPECTION")
print("=" * 50)

# =====================================
# 2. Dataset Dimensions
# =====================================

print("\nDataset Shape:")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

# =====================================
# 3. First Five Records
# =====================================

print("\nFirst Five Records:")
print(df.head())

# =====================================
# 4. Column Information
# =====================================

print("\nDataset Information:")
df.info()

# =====================================
# 5. Missing Values
# =====================================

print("\nMissing Values:")
print(df.isnull().sum().sum())

# =====================================
# 6. Duplicate Records
# =====================================

print("\nDuplicate Records:")
print(df.duplicated().sum())

# =====================================
# 7. Statistical Summary
# =====================================

print("\nStatistical Summary:")
print(df.describe())

# =====================================
# 8. Target Variable
# =====================================

print("\nAppliances Energy Consumption:")
print(df["Appliances"].describe())

print("\nInspection Completed Successfully!")