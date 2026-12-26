
# Day 2 - Machine Learning Report

## Project
Enterprise AI Customer Intelligence & Operations Platform

## 1. Dataset
- Dataset: ml_training_data.csv
- Total records: 500
- Total columns: 9
- Data type: Synthetic demonstration data

## 2. Revenue Prediction - Regression

Algorithms evaluated:
- Linear Regression
- Ridge Regression
- Lasso Regression

Best model: Ridge Regression

Evaluation results:
- MAE: 1084.52
- RMSE: 1402.65
- R2 Score: 0.8123

Saved model:
models/revenue_model.joblib

Metrics:
outputs/ml_results/revenue_model_metrics.csv

## 3. Customer Churn Prediction - Classification

Algorithms evaluated:
- Logistic Regression
- Decision Tree
- Random Forest

Best model by F1 score: Random Forest

Evaluation results:
- Accuracy: 0.81
- Precision: 0.8154
- Recall: 0.8833
- F1 Score: 0.8480
- ROC-AUC: 0.8496

Saved model:
models/churn_model.joblib

Metrics:
outputs/ml_results/churn_model_metrics.csv

## 4. Customer Segmentation - Clustering

Algorithm: K-Means

Features:
- Annual income
- Purchase frequency
- Average order value
- Tenure months
- Days since last purchase

Tested cluster counts: K = 2 to 6

Selected K: 6

Best silhouette score: 0.1825

Saved model:
models/customer_segmentation.joblib

Generated files:
- outputs/ml_results/customer_segments.csv
- outputs/ml_results/segmentation_metrics.csv
- outputs/ml_results/customer_segmentation_evaluation.png

Note: The silhouette score indicates weak cluster separation. 
The six segments are exploratory and should not be treated as 
validated business customer groups.

## 5. Technical Implementation

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib
- Train-test split
- ColumnTransformer
- Pipeline
- StandardScaler
- Model evaluation metrics

## 6. Conclusion

Three machine learning workflows were implemented:
1. Revenue prediction
2. Customer churn classification
3. Customer segmentation

Models, evaluation metrics and segmentation outputs were saved.

Important limitation:
The dataset is synthetic and intended for demonstrating 
machine learning workflows. Real company data is required 
for meaningful business validation.
