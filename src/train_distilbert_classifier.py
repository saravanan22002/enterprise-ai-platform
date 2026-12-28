
import pandas as pd
import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
from transformers import AutoTokenizer, AutoModelForSequenceClassification

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "data" / "processed" / "nlp_training_data.csv"
MODEL_DIR = BASE_DIR / "models" / "distilbert_ticket_classifier"
OUTPUT_DIR = BASE_DIR / "outputs" / "nlp_results"

MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 128
EPOCHS = 3
BATCH_SIZE = 4

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

torch.manual_seed(42)


def main():
    print("Loading ticket dataset...")

    df = pd.read_csv(DATA_FILE)

    X = df["ticket_text"].fillna("").astype(str)
    y = df["category"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    encoder = LabelEncoder()
    y_train = encoder.fit_transform(y_train)
    y_test = encoder.transform(y_test)

    print("Loading DistilBERT tokenizer and classifier...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(encoder.classes_)
    )

    # Freeze the pretrained encoder to reduce CPU training cost.
    for parameter in model.base_model.parameters():
        parameter.requires_grad = False

    train_tokens = tokenizer(
        X_train.tolist(),
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )

    test_tokens = tokenizer(
        X_test.tolist(),
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )

    train_dataset = TensorDataset(
        train_tokens["input_ids"],
        train_tokens["attention_mask"],
        torch.tensor(y_train, dtype=torch.long)
    )

    test_dataset = TensorDataset(
        test_tokens["input_ids"],
        test_tokens["attention_mask"],
        torch.tensor(y_test, dtype=torch.long)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE
    )

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=0.001
    )

    criterion = nn.CrossEntropyLoss()

    print("Training DistilBERT classification head...")

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0

        for input_ids, attention_mask, labels in train_loader:
            optimizer.zero_grad()

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            loss = criterion(outputs.logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(
            f"Epoch {epoch + 1}/{EPOCHS} "
            f"- Loss: {total_loss / len(train_loader):.4f}"
        )

    model.eval()

    predictions = []
    actual_labels = []

    with torch.no_grad():
        for input_ids, attention_mask, labels in test_loader:
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            predictions.extend(
                outputs.logits.argmax(dim=1).tolist()
            )
            actual_labels.extend(labels.tolist())

    accuracy = accuracy_score(actual_labels, predictions)

    print("\nDistilBERT Classification Results")
    print("---------------------------------")
    print("Accuracy:", round(accuracy, 4))

    print("\nClassification Report:")
    print(classification_report(
        actual_labels,
        predictions,
        labels=list(range(len(encoder.classes_))),
        target_names=encoder.classes_,
        zero_division=0
    ))

    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)

    pd.DataFrame(
        classification_report(
            actual_labels,
            predictions,
            labels=list(range(len(encoder.classes_))),
            target_names=encoder.classes_,
            output_dict=True,
            zero_division=0
        )
    ).transpose().to_csv(
        OUTPUT_DIR / "distilbert_classification_report.csv"
    )

    print("\nModel saved:", MODEL_DIR)
    print("Evaluation report saved successfully.")


if __name__ == "__main__":
    main()
