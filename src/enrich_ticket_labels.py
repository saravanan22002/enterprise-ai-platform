
import pandas as pd
import re
import spacy
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "processed" / "nlp_training_data.csv"
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "nlp_enriched_data.csv"

nlp = spacy.load("en_core_web_sm")


def classify_priority(text):
    text = text.lower()

    high_words = [
        "urgent", "immediately", "twice", "charged",
        "crashes", "unable", "damaged", "not arrived"
    ]

    medium_words = [
        "slowly", "incorrect", "cancel",
        "problem", "error", "wrong"
    ]

    if any(word in text for word in high_words):
        return "High"

    if any(word in text for word in medium_words):
        return "Medium"

    return "Low"


def classify_intent(text):
    text = text.lower()

    if any(word in text for word in [
        "refund", "charged", "payment", "invoice",
        "receipt", "billing"
    ]):
        return "Billing Request"

    if any(word in text for word in [
        "deliver", "shipment", "package", "order", "tracking"
    ]):
        return "Delivery Request"

    if any(word in text for word in [
        "crashes", "error", "login", "password",
        "application", "website", "upload", "dashboard", "account"
    ]):
        return "Technical Support"

    if any(word in text for word in [
        "thank", "excellent", "perfectly"
    ]):
        return "Positive Feedback"

    if any(word in text for word in [
        "please help", "help me", "update"
    ]):
        return "General Assistance"

    return "General Inquiry"


def extract_entities(text):
    doc = nlp(text)

    names = [
        ent.text for ent in doc.ents
        if ent.label_ == "PERSON"
    ]

    dates = [
        ent.text for ent in doc.ents
        if ent.label_ == "DATE"
    ]

    organizations = [
        ent.text for ent in doc.ents
        if ent.label_ == "ORG"
    ]

    amounts = re.findall(
        r"(?:₹|Rs\.?|INR|\$)\s?\d+(?:,\d{3})*(?:\.\d{1,2})?",
        text
    )

    return pd.Series({
        "person_names": ", ".join(names),
        "dates": ", ".join(dates),
        "monetary_amounts": ", ".join(amounts),
        "organizations": ", ".join(organizations)
    })


def main():
    df = pd.read_csv(INPUT_FILE)

    df["priority"] = df["ticket_text"].apply(classify_priority)
    df["intent"] = df["ticket_text"].apply(classify_intent)

    entities = df["ticket_text"].apply(extract_entities)

    df = pd.concat([df, entities], axis=1)

    df.to_csv(OUTPUT_FILE, index=False)

    print("Ticket enrichment completed!")
    print("Total tickets:", len(df))

    print("\nPriority distribution:")
    print(df["priority"].value_counts())

    print("\nIntent distribution:")
    print(df["intent"].value_counts())

    print("\nEntity extraction preview:")
    print(df[[
        "ticket_text",
        "person_names",
        "dates",
        "monetary_amounts",
        "organizations"
    ]].head().to_string(index=False))

    print("\nSaved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
