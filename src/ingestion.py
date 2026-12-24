
import json
from pathlib import Path

import pandas as pd


class DataIngestion:
    def __init__(self, raw_dir, processed_dir):
        self.raw_dir = Path(raw_dir)
        self.processed_dir = Path(processed_dir)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

    def load_csv(self, filename):
        path = self.raw_dir / filename
        return pd.read_csv(path)

    def load_excel(self, filename):
        path = self.raw_dir / filename
        return pd.read_excel(path)

    def load_json(self, filename):
        path = self.raw_dir / filename
        with open(path, "r", encoding="utf-8") as file:
            return pd.DataFrame(json.load(file))

    def clean_data(self, df, dataset_name):
        print(f"\nCleaning {dataset_name}...")

        original_rows = len(df)

        # Remove exact duplicate rows
        df = df.drop_duplicates()

        # Handle missing numeric and text values
        for column in df.columns:
            if pd.api.types.is_numeric_dtype(df[column]):
                median_value = df[column].median()
                df[column] = df[column].fillna(median_value)
            else:
                df[column] = df[column].fillna("Unknown")

        # Standardise column names
        df.columns = [
            column.strip().lower().replace(" ", "_")
            for column in df.columns
        ]

        print(f"Original rows: {original_rows}")
        print(f"Cleaned rows: {len(df)}")
        print(f"Duplicates removed: {original_rows - len(df)}")

        return df

    def save_data(self, df, filename):
        output_path = self.processed_dir / filename
        df.to_csv(output_path, index=False)
        print(f"Saved: {output_path}")

    def run(self):
        customers = self.load_csv("customers.csv")
        sales = self.load_excel("sales.xlsx")
        tickets = self.load_json("support_tickets.json")

        customers = self.clean_data(customers, "Customers")
        sales = self.clean_data(sales, "Sales")
        tickets = self.clean_data(tickets, "Support Tickets")

        # Correct date type
        sales["date"] = pd.to_datetime(sales["date"], errors="coerce")

        self.save_data(customers, "customers_clean.csv")
        self.save_data(sales, "sales_clean.csv")
        self.save_data(tickets, "tickets_clean.csv")

        print("\nAll datasets loaded and cleaned successfully!")

        return customers, sales, tickets


if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parent.parent

    ingestion = DataIngestion(
        raw_dir=BASE_DIR / "data" / "raw",
        processed_dir=BASE_DIR / "data" / "processed"
    )

    ingestion.run()
