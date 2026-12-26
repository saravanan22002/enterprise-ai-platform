
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "data" / "processed" / "ml_training_data.csv"
MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "outputs" / "ml_results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_FILE)

# Select customer features
features = [
    "annual_income",
    "purchase_frequency",
    "average_order_value",
    "tenure_months",
    "days_since_last_purchase"
]

X = df[features]

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Test different cluster counts
inertias = []
silhouette_scores = []

for k in range(2, 7):

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(X_scaled)

    inertias.append(kmeans.inertia_)
    score = silhouette_score(X_scaled, labels)
    silhouette_scores.append(score)

    print(f"K={k}")
    print("Inertia:", round(kmeans.inertia_, 2))
    print("Silhouette Score:", round(score, 4))
    print()

# Select best K using highest silhouette score
best_k = list(range(2, 7))[silhouette_scores.index(max(silhouette_scores))]

print("Best number of clusters:", best_k)

# Train final model
final_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("kmeans", KMeans(
        n_clusters=best_k,
        random_state=42,
        n_init=10
    ))
])

df["customer_segment"] = final_pipeline.fit_predict(X)

# Save customer segments
output_file = RESULT_DIR / "customer_segments.csv"
df.to_csv(output_file, index=False)

# Save model
joblib.dump(
    final_pipeline,
    MODEL_DIR / "customer_segmentation.joblib"
)

# Save evaluation metrics
metrics_df = pd.DataFrame({
    "k": list(range(2, 7)),
    "inertia": inertias,
    "silhouette_score": silhouette_scores
})

metrics_df.to_csv(
    RESULT_DIR / "segmentation_metrics.csv",
    index=False
)

# Create Elbow and Silhouette charts
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].plot(range(2, 7), inertias, marker="o")
axes[0].set_title("Elbow Method")
axes[0].set_xlabel("Number of Clusters")
axes[0].set_ylabel("Inertia")

axes[1].plot(range(2, 7), silhouette_scores, marker="o")
axes[1].set_title("Silhouette Scores")
axes[1].set_xlabel("Number of Clusters")
axes[1].set_ylabel("Silhouette Score")

plt.tight_layout()

chart_file = RESULT_DIR / "customer_segmentation_evaluation.png"
plt.savefig(chart_file, dpi=300)
plt.close()

print("Customer segmentation completed!")
print("Best K:", best_k)
print("Customer segments saved:", output_file)
print("Model saved successfully!")
print("Evaluation metrics saved!")
print("Evaluation chart saved!")
print("\nCustomer distribution:")
print(df["customer_segment"].value_counts().sort_index())
