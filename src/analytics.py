
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

customers = pd.read_csv(DATA_DIR / "customers_clean.csv")
sales = pd.read_csv(DATA_DIR / "sales_clean.csv")
tickets = pd.read_csv(DATA_DIR / "tickets_clean.csv")

sales["date"] = pd.to_datetime(sales["date"])

# Numerical aggregations
total_revenue = sales["amount"].sum()
average_sale = sales["amount"].mean()
highest_sale = sales["amount"].max()
lowest_sale = sales["amount"].min()

# Revenue by customer
revenue_by_customer = sales.groupby(
    "customer_id"
)["amount"].sum().reset_index()

# Monthly sales
sales["month"] = sales["date"].dt.to_period("M").astype(str)

monthly_sales = sales.groupby(
    "month"
)["amount"].sum().reset_index()

# Support tickets by category
tickets_by_category = tickets.groupby(
    "category"
)["ticket_id"].count().reset_index(name="ticket_count")

# Save aggregation results
revenue_by_customer.to_csv(
    REPORT_DIR / "revenue_by_customer.csv", index=False
)

monthly_sales.to_csv(
    REPORT_DIR / "monthly_sales.csv", index=False
)

tickets_by_category.to_csv(
    REPORT_DIR / "tickets_by_category.csv", index=False
)

# Exploratory summary
report = f"""
ENTERPRISE CUSTOMER INTELLIGENCE
EXPLORATORY DATA ANALYSIS REPORT
================================

DATASET SUMMARY
Customers: {len(customers)}
Sales records: {len(sales)}
Support tickets: {len(tickets)}

SALES ANALYSIS
Total revenue: {total_revenue}
Average sale: {average_sale:.2f}
Highest sale: {highest_sale}
Lowest sale: {lowest_sale}

REVENUE BY CUSTOMER
{revenue_by_customer.to_string(index=False)}

MONTHLY SALES
{monthly_sales.to_string(index=False)}

SUPPORT TICKETS BY CATEGORY
{tickets_by_category.to_string(index=False)}
"""

report_path = REPORT_DIR / "exploratory_report.txt"
report_path.write_text(report, encoding="utf-8")

print(report)
print("\nExploratory report saved successfully!")
