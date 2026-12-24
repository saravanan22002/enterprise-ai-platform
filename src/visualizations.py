
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
CHART_DIR = BASE_DIR / "outputs" / "charts"

CHART_DIR.mkdir(parents=True, exist_ok=True)

customers = pd.read_csv(DATA_DIR / "customers_clean.csv")
sales = pd.read_csv(DATA_DIR / "sales_clean.csv")
tickets = pd.read_csv(DATA_DIR / "tickets_clean.csv")

sales["date"] = pd.to_datetime(sales["date"])
sales["month"] = sales["date"].dt.to_period("M").astype(str)

# Chart 1: Monthly revenue line chart
monthly = sales.groupby("month")["amount"].sum()

plt.figure(figsize=(8, 5))
plt.plot(monthly.index, monthly.values, marker="o")
plt.title("Monthly Revenue Trend")
plt.xlabel("Month")
plt.ylabel("Revenue")
plt.grid(True)
plt.tight_layout()
plt.savefig(CHART_DIR / "01_monthly_revenue.png")
plt.close()

# Chart 2: Revenue by customer bar chart
customer_revenue = sales.groupby("customer_id")["amount"].sum()

plt.figure(figsize=(8, 5))
customer_revenue.plot(kind="bar")
plt.title("Revenue by Customer")
plt.xlabel("Customer ID")
plt.ylabel("Revenue")
plt.tight_layout()
plt.savefig(CHART_DIR / "02_revenue_by_customer.png")
plt.close()

# Chart 3: Sales amount histogram
plt.figure(figsize=(8, 5))
plt.hist(sales["amount"], bins=5, edgecolor="black")
plt.title("Sales Amount Distribution")
plt.xlabel("Sale Amount")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(CHART_DIR / "03_sales_histogram.png")
plt.close()

# Chart 4: Customer age vs income scatter plot
plt.figure(figsize=(8, 5))
plt.scatter(customers["age"], customers["annual_income"])
plt.title("Customer Age vs Annual Income")
plt.xlabel("Age")
plt.ylabel("Annual Income")
plt.tight_layout()
plt.savefig(CHART_DIR / "04_customer_scatter.png")
plt.close()

# Chart 5: Support tickets by category
ticket_counts = tickets["category"].value_counts()

plt.figure(figsize=(8, 5))
ticket_counts.plot(kind="bar")
plt.title("Support Tickets by Category")
plt.xlabel("Ticket Category")
plt.ylabel("Number of Tickets")
plt.tight_layout()
plt.savefig(CHART_DIR / "05_ticket_categories.png")
plt.close()

print("All 5 visualisations created successfully!")

for chart in sorted(CHART_DIR.glob("*.png")):
    print(chart.name)
