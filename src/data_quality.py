
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"


def validate_dataset(file_name):
    file_path = DATA_DIR / file_name

    print(f"\nChecking: {file_name}")

    # Read CSV and explicitly convert sales date
    df = pd.read_csv(file_path)

    if file_name == "sales_clean.csv":
        df["date"] = pd.to_datetime(df["date"], errors="coerce")

    print(f"Rows: {len(df)}")
    print(f"Columns: {len(df.columns)}")

    missing = df.isnull().sum().sum()
    duplicates = df.duplicated().sum()

    print(f"Missing values: {missing}")
    print(f"Duplicate rows: {duplicates}")

    print("\nColumn data types:")
    print(df.dtypes)

    if missing == 0 and duplicates == 0:
        print("Data quality check: PASSED")
    else:
        print("Data quality check: REVIEW REQUIRED")


if __name__ == "__main__":
    files = [
        "customers_clean.csv",
        "sales_clean.csv",
        "tickets_clean.csv",
        "customers_enriched.csv",
    ]

    for file_name in files:
        validate_dataset(file_name)

