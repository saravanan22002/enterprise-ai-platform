
import pandas as pd
import torch
import torch.nn as nn
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "data" / "processed" / "nlp_training_data.csv"
BASELINE_FILE = BASE_DIR / "models" / "ticket_classifier.joblib"
NN_FILE = BASE_DIR / "models" / "ticket_nn_model.pth"
OUTPUT_FILE = BASE_DIR / "outputs" / "nlp_results" / "ticket_model_comparison.csv"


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
    print("Loading ticket dataset...")

    df = pd.read_csv(DATA_FILE)

    X = df["ticket_text"].fillna("").astype(str)
    y = df["category"].astype(str)

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Evaluate TF-IDF + Logistic Regression
    baseline = joblib.load(BASELINE_FILE)
    baseline_predictions = baseline.predict(X_test)

    # Load PyTorch model
    checkpoint = torch.load(
        NN_FILE,
        map_location="cpu",
        weights_only=False
    )

    vectorizer = checkpoint["vectorizer"]
    encoder = checkpoint["label_encoder"]

    model = TicketNeuralNetwork(
        checkpoint["input_size"],
        checkpoint["num_classes"]
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    X_test_vectorized = vectorizer.transform(X_test).toarray()
    X_test_tensor = torch.tensor(
        X_test_vectorized,
        dtype=torch.float32
    )

    with torch.no_grad():
        predictions = model(X_test_tensor).argmax(dim=1).numpy()

    nn_predictions = encoder.inverse_transform(predictions)

    # Calculate comparison metrics
    results = []

    for model_name, model_predictions in [
        ("TF-IDF + Logistic Regression", baseline_predictions),
        ("TF-IDF + PyTorch Neural Network", nn_predictions)
    ]:
        results.append({
            "model": model_name,
            "accuracy": accuracy_score(y_test, model_predictions),
            "precision": precision_score(
                y_test, model_predictions, average="weighted",
                zero_division=0
            ),
            "recall": recall_score(
                y_test, model_predictions, average="weighted",
                zero_division=0
            ),
            "f1_score": f1_score(
                y_test, model_predictions, average="weighted",
                zero_division=0
            )
        })

    comparison = pd.DataFrame(results)
    comparison.to_csv(OUTPUT_FILE, index=False)

    print("\nTicket Model Comparison")
    print("-----------------------")
    print(comparison.to_string(index=False))

    print("\nComparison report saved to:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()
