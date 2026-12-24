
import numpy as np
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

np.random.seed(42)

n = 500

age = np.random.randint(20, 65, n)
annual_income = np.random.randint(200000, 1500000, n)
purchase_frequency = np.random.randint(1, 20, n)
average_order_value = np.random.randint(500, 10000, n)
tenure_months = np.random.randint(1, 60, n)
days_since_last_purchase = np.random.randint(1, 180, n)
support_ticket_count = np.random.randint(0, 10, n)

monthly_revenue = (
    purchase_frequency * average_order_value / 12
    + annual_income * 0.002
    + np.random.normal(0, 500, n)
)

monthly_revenue = np.maximum(monthly_revenue, 100)

churn_score = (
    0.025 * days_since_last_purchase
    + 0.35 * support_ticket_count
    - 0.06 * tenure_months
    - 1.5
)

churn_probability = 1 / (1 + np.exp(-churn_score))
churn = np.random.binomial(1, churn_probability)

df = pd.DataFrame({
    "age": age,
    "annual_income": annual_income,
    "purchase_frequency": purchase_frequency,
    "average_order_value": average_order_value,
    "tenure_months": tenure_months,
    "days_since_last_purchase": days_since_last_purchase,
    "support_ticket_count": support_ticket_count,
    "monthly_revenue": monthly_revenue.round(2),
    "churn": churn
})

output_file = OUTPUT_DIR / "ml_training_data.csv"
df.to_csv(output_file, index=False)

print("Synthetic ML dataset created successfully!")
print("Total records:", len(df))
print("Total columns:", len(df.columns))
print("Churn distribution:")
print(df["churn"].value_counts())
print("Saved to:", output_file)
