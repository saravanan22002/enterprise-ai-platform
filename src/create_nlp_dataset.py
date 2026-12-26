
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

tickets = [
    # Billing
    ("I was charged twice for my monthly subscription", "Billing", "Negative"),
    ("Please explain the extra amount on my invoice", "Billing", "Negative"),
    ("I need a copy of my payment receipt", "Billing", "Neutral"),
    ("My refund has not arrived yet", "Billing", "Negative"),
    ("Thank you for resolving my billing issue", "Billing", "Positive"),
    ("I want to update my payment method", "Billing", "Neutral"),
    ("The invoice contains an incorrect charge", "Billing", "Negative"),
    ("Payment was successful and everything looks good", "Billing", "Positive"),
    ("Please cancel the duplicate payment", "Billing", "Negative"),
    ("I received my refund successfully", "Billing", "Positive"),

    # Technical
    ("The application crashes whenever I log in", "Technical", "Negative"),
    ("I cannot reset my account password", "Technical", "Negative"),
    ("The website is loading very slowly", "Technical", "Negative"),
    ("I am unable to upload my documents", "Technical", "Negative"),
    ("The application works perfectly now", "Technical", "Positive"),
    ("Please help me install the latest update", "Technical", "Neutral"),
    ("The dashboard displays an unexpected error", "Technical", "Negative"),
    ("Thank you for fixing the login problem", "Technical", "Positive"),
    ("My account page is not opening", "Technical", "Negative"),
    ("The new application update is excellent", "Technical", "Positive"),

    # Delivery
    ("My order has not been delivered yet", "Delivery", "Negative"),
    ("The package arrived later than expected", "Delivery", "Negative"),
    ("Please provide my shipment tracking details", "Delivery", "Neutral"),
    ("I received the wrong product in my package", "Delivery", "Negative"),
    ("My order arrived safely and on time", "Delivery", "Positive"),
    ("The delivery person was very helpful", "Delivery", "Positive"),
    ("I want to know the expected delivery date", "Delivery", "Neutral"),
    ("The package was damaged during delivery", "Delivery", "Negative"),
    ("Thank you for the fast delivery service", "Delivery", "Positive"),
    ("My shipment tracking information is unavailable", "Delivery", "Negative"),
]

df = pd.DataFrame(
    tickets,
    columns=["ticket_text", "category", "sentiment"]
)

df.insert(0, "ticket_id", range(1001, 1001 + len(df)))

output_file = OUTPUT_DIR / "nlp_training_data.csv"

df.to_csv(output_file, index=False)

print("NLP dataset created successfully!")
print("Total tickets:", len(df))
print("\nCategory distribution:")
print(df["category"].value_counts())

print("\nSentiment distribution:")
print(df["sentiment"].value_counts())

print("\nSaved to:", output_file)

