# Day 3 – Ticket Intelligence and NLP Report

## 1. Objective
Develop an NLP-based ticket intelligence system to automatically classify customer support tickets and identify customer sentiment.

## 2. Dataset
- Source: Synthetic demonstration dataset.
- Total tickets: 30.
- Categories: Billing, Technical, Delivery.
- Sentiments: Negative, Neutral, Positive.

## 3. Models Developed

### Ticket Category Classification
- TF-IDF text vectorization.
- Logistic Regression classifier.
- Test accuracy: 83.33%.

### Sentiment Analysis
- TF-IDF text vectorization.
- Logistic Regression classifier.
- Test accuracy: 50%.

## 4. Prediction Demonstration

Sample input:

"I was charged twice for my order and need a refund immediately."

Predictions:
- Category: Billing
- Sentiment: Negative

## 5. Saved Artifacts
- `models/ticket_classifier.joblib`
- `models/sentiment_model.joblib`
- `outputs/nlp_results/ticket_classification_report.csv`
- `outputs/nlp_results/sentiment_classification_report.csv`
- `src/predict_ticket.py`

## 6. Limitations
The training dataset contains only 30 synthetic examples, and the test set contains only 6 examples. Therefore, the reported accuracy scores are preliminary and should not be treated as production performance.

A larger, representative, labelled dataset is required for reliable evaluation.

## 7. Conclusion
Implemented a baseline NLP ticket intelligence workflow using TF-IDF and Logistic Regression for ticket category classification and sentiment prediction. Successfully tested the prediction script with a sample customer ticket.



##  Additional Ticket Intelligence Features

### Priority Classification
Implemented rule-based priority classification:
- High
- Medium
- Low

### Intent Classification
Implemented ticket intent detection:
- Billing Request
- Delivery Request
- Technical Support
- Positive Feedback
- General Assistance
- General Inquiry

### Named Entity Recognition
Integrated spaCy with the en_core_web_sm model.

Extracted entities:
- Person names
- Dates
- Organizations
- Monetary amounts (using regular expressions)

### Automated Testing
Created tests/test_ticket_enrichment.py.

Results:
- Priority tests: Passed
- Intent tests: Passed
- Person extraction: Passed
- Date extraction: Passed
- Monetary extraction: Passed
- Organization extraction: Passed

Total project tests: 15 passed, 0 failed.



## PyTorch Neural Network Classification

### Model Architecture
Implemented a feed-forward neural network using PyTorch.

Architecture:
- TF-IDF input features
- Input layer: 64 neurons
- ReLU activation
- Dropout: 0.2
- Hidden layer: 32 neurons
- ReLU activation
- Output layer: 3 ticket categories

Training configuration:
- Optimizer: Adam
- Loss function: CrossEntropyLoss
- Learning rate: 0.001
- Epochs: 30
- Batch size: 8

### Model Comparison

Compared two models using the same stratified 80/20 train-test split.

| Metric | Logistic Regression | PyTorch Neural Network |
|---|---:|---:|
| Accuracy | 83.33% | 83.33% |
| Precision | 88.89% | 88.89% |
| Recall | 83.33% | 83.33% |
| F1-score | 82.22% | 82.22% |

### Saved Artifacts
- `src/train_ticket_nn.py`
- `src/compare_ticket_models.py`
- `models/ticket_nn_model.pth`
- `outputs/nlp_results/ticket_model_comparison.csv`

### Evaluation Limitations
- The dataset contains only 30 synthetic tickets.
- The test set contains only 6 tickets.
- Results are preliminary and cannot establish production performance.
- A larger real-world labelled dataset and repeated evaluation are required.

### Conclusion
Implemented and evaluated a PyTorch neural network for ticket category classification. Compared it with the TF-IDF and Logistic Regression baseline using identical test data. Both models achieved 83.33% accuracy and 82.22% weighted F1-score.



## DistilBERT Transformer Classification

### Model
- Pretrained model: distilbert-base-uncased
- Architecture: DistilBERT
- Parameters: approximately 66.4 million
- Encoder: Frozen pretrained encoder
- Training: Classification head only
- Epochs: 3
- Batch size: 4
- Maximum sequence length: 128
- Optimizer: AdamW

### Evaluation Results

| Metric | Result |
|---|---:|
| Accuracy | 66.67% |
| Weighted Precision | 72.22% |
| Weighted Recall | 66.67% |
| Weighted F1-score | 65.56% |

### Model Artifacts
- `src/train_distilbert_classifier.py`
- `models/distilbert_ticket_classifier/`
- `outputs/nlp_results/distilbert_classification_report.csv`

### Comparison of Three Models

| Model | Accuracy |
|---|---:|
| TF-IDF + Logistic Regression | 83.33% |
| TF-IDF + PyTorch Neural Network | 83.33% |
| DistilBERT | 66.67% |

### Limitations
- Only 30 synthetic tickets were available.
- Evaluation used only 6 test tickets.
- The DistilBERT encoder was frozen.
- Only the classification head was trained.
- Results are preliminary and require validation on a larger real-world dataset.

### Conclusion
Implemented a Transformer-based ticket classification experiment using pretrained DistilBERT. Compared its results with traditional machine learning and a PyTorch neural network.
