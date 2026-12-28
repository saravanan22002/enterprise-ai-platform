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
