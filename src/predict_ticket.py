
from pathlib import Path
import joblib

BASE_DIR = Path(__file__).resolve().parent.parent

category_model_path = BASE_DIR / "models" / "ticket_classifier.joblib"
sentiment_model_path = BASE_DIR / "models" / "sentiment_model.joblib"

category_model = joblib.load(category_model_path)
sentiment_model = joblib.load(sentiment_model_path)

print("Enterprise AI - Ticket Intelligence Demo")
print("----------------------------------------")

ticket_text = input("Enter customer support ticket: ").strip()

if not ticket_text:
    print("Please enter a valid ticket description.")
else:
    category = category_model.predict([ticket_text])[0]
    sentiment = sentiment_model.predict([ticket_text])[0]

    print("\nPrediction Results")
    print("------------------")
    print("Ticket:", ticket_text)
    print("Predicted Category:", category)
    print("Predicted Sentiment:", sentiment)
