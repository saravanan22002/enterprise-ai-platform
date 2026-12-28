
import pandas as pd
import torch
import torch.nn as nn

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
from torch.utils.data import TensorDataset, DataLoader

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "processed" / "nlp_training_data.csv"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs" / "nlp_results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

torch.manual_seed(42)


class TicketNeuralNetwork(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        return self.network(x)


def main():
    df = pd.read_csv(DATA_FILE)

    X = df["ticket_text"].fillna("").astype(str)
    y = df["category"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    encoder = LabelEncoder()
    y_train = encoder.fit_transform(y_train)
    y_test = encoder.transform(y_test)

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        max_features=1000
    )

    X_train = vectorizer.fit_transform(X_train).toarray()
    X_test = vectorizer.transform(X_test).toarray()

    X_train = torch.tensor(X_train, dtype=torch.float32)
    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.long)
    y_test = torch.tensor(y_test, dtype=torch.long)

    loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=8,
        shuffle=True
    )

    model = TicketNeuralNetwork(
        X_train.shape[1],
        len(encoder.classes_)
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    print("Training corrected PyTorch model...")

    for epoch in range(30):
        model.train()
        total_loss = 0

        for batch_X, batch_y in loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        if (epoch + 1) % 10 == 0:
            print(
                f"Epoch {epoch + 1}/30 "
                f"- Loss: {total_loss / len(loader):.4f}"
            )

    model.eval()

    with torch.no_grad():
        predictions = model(X_test).argmax(dim=1)

    y_true = y_test.numpy()
    y_pred = predictions.numpy()

    accuracy = accuracy_score(y_true, y_pred)

    print("\nCorrected PyTorch Results")
    print("-------------------------")
    print("Accuracy:", round(accuracy, 4))
    print("\nClassification Report:")
    print(classification_report(
        y_true,
        y_pred,
        labels=list(range(len(encoder.classes_))),
        target_names=encoder.classes_,
        zero_division=0
    ))

    torch.save({
        "model_state_dict": model.state_dict(),
        "input_size": X_train.shape[1],
        "num_classes": len(encoder.classes_),
        "classes": encoder.classes_.tolist(),
        "vectorizer": vectorizer,
        "label_encoder": encoder
    }, MODEL_DIR / "ticket_nn_model.pth")

    print("Model saved: models/ticket_nn_model.pth")


if __name__ == "__main__":
    main()
