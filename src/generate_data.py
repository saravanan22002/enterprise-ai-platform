
import json
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

# 1. Customer dataset (CSV)
customers = pd.DataFrame([
    {"customer_id": 1, "name": "Arun", "city": "Chennai", "age": 28, "annual_income": 500000},
    {"customer_id": 2, "name": "Priya", "city": "Bangalore", "age": 35, "annual_income": 750000},
    {"customer_id": 3, "name": "Kumar", "city": "Chennai", "age": 42, "annual_income": 900000},
    {"customer_id": 4, "name": "Divya", "city": "Coimbatore", "age": None, "annual_income": 600000},
    {"customer_id": 5, "name": "Ravi", "city": "Madurai", "age": 31, "annual_income": 550000},
    {"customer_id": 5, "name": "Ravi", "city": "Madurai", "age": 31, "annual_income": 550000},
])

customers.to_csv(RAW_DIR / "customers.csv", index=False)

# 2. Sales dataset (Excel)
sales = pd.DataFrame([
    {"sale_id": 101, "customer_id": 1, "amount": 15000, "date": "2026-01-10"},
    {"sale_id": 102, "customer_id": 2, "amount": 25000, "date": "2026-01-15"},
    {"sale_id": 103, "customer_id": 3, "amount": 18000, "date": "2026-02-05"},
    {"sale_id": 104, "customer_id": 4, "amount": 12000, "date": "2026-02-12"},
    {"sale_id": 105, "customer_id": 1, "amount": 22000, "date": "2026-03-01"},
    {"sale_id": 106, "customer_id": 6, "amount": 9000, "date": "2026-03-05"},
])

sales.to_excel(RAW_DIR / "sales.xlsx", index=False)

# 3. Support tickets dataset (JSON)
tickets = [
    {"ticket_id": 201, "customer_id": 1, "category": "Billing", "priority": "High", "status": "Open"},
    {"ticket_id": 202, "customer_id": 2, "category": "Technical", "priority": "Medium", "status": "Closed"},
    {"ticket_id": 203, "customer_id": 3, "category": "Delivery", "priority": "Low", "status": "Open"},
    {"ticket_id": 204, "customer_id": 4, "category": "Billing", "priority": "High", "status": "Open"},
    {"ticket_id": 205, "customer_id": 5, "category": "Technical", "priority": "Medium", "status": "Closed"},
]

with open(RAW_DIR / "support_tickets.json", "w", encoding="utf-8") as file:
    json.dump(tickets, file, indent=4)

print("Sample enterprise datasets created successfully!")
print(f"Location: {RAW_DIR}")
print("Files: customers.csv, sales.xlsx, support_tickets.json")
