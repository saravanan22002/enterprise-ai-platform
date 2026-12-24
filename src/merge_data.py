
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"

customers = pd.read_csv(DATA_DIR / "customers_clean.csv")
sales = pd.read_csv(DATA_DIR / "sales_clean.csv")
tickets = pd.read_csv(DATA_DIR / "tickets_clean.csv")

# Inner join
inner_merged = pd.merge(
    customers, sales, on="customer_id", how="inner"
)

# Left join
left_merged = pd.merge(
    customers, sales, on="customer_id", how="left"
)

# Outer join
outer_merged = pd.merge(
    customers, sales, on="customer_id", how="outer"
)

# Save merged datasets
inner_merged.to_csv(DATA_DIR / "inner_merged.csv", index=False)
left_merged.to_csv(DATA_DIR / "left_merged.csv", index=False)
outer_merged.to_csv(DATA_DIR / "outer_merged.csv", index=False)

# Customer and support ticket join
customer_tickets = pd.merge(
    customers, tickets, on="customer_id", how="left"
)

customer_tickets.to_csv(
    DATA_DIR / "customer_tickets.csv", index=False
)

print("DATA MERGING RESULTS")
print("--------------------")
print("Inner join rows:", len(inner_merged))
print("Left join rows:", len(left_merged))
print("Outer join rows:", len(outer_merged))
print("Customer-ticket rows:", len(customer_tickets))

print("\nAll merged datasets saved successfully!")
