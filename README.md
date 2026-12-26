# Enterprise AI Customer Intelligence & Operations Platform

An end-to-end Enterprise AI project that combines Data Engineering, Machine Learning, Natural Language Processing (NLP), Large Language Models (LLMs), Retrieval-Augmented Generation (RAG), and AI Agents.

## Project Overview

This platform demonstrates how AI can help businesses understand customer behaviour, predict churn, forecast revenue, classify support tickets, analyse company documents, and answer questions using an AI-powered knowledge assistant.

The project was implemented in four development phases.

## Technologies Used

- **Programming:** Python
- **Data Engineering:** Pandas, NumPy
- **Data Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **NLP:** TF-IDF, Logistic Regression
- **LLM:** Ollama, Qwen 2.5 1.5B
- **Embeddings:** Sentence Transformers (all-MiniLM-L6-v2)
- **RAG:** Semantic Search, Cosine Similarity
- **API:** FastAPI, Uvicorn
- **Testing:** Pytest
- **Version Control:** Git

## Project Implementation

### Day 1 – Data Engineering and Exploratory Data Analysis

- Loaded customer, sales, and support ticket datasets from CSV, Excel, and JSON.
- Performed data cleaning and duplicate removal.
- Handled missing values and standardized columns.
- Integrated customer data using different join operations.
- Enriched customer data using a REST API.
- Performed exploratory data analysis.
- Generated five business visualizations.

**Key result:** Analysed sample sales data with total revenue of 101,000.

### Day 2 – Machine Learning

Implemented and compared machine learning models.

**Revenue Prediction**
- Linear Regression
- Ridge Regression
- Lasso Regression

Best model: Ridge Regression.

- RMSE: 1,402.65
- R²: 0.8123

**Customer Churn Prediction**
- Logistic Regression
- Decision Tree
- Random Forest

**Customer Segmentation**
- KMeans clustering
- Elbow and silhouette evaluation

Saved trained models using Joblib.

### Day 3 – Ticket Intelligence and NLP

- Created a synthetic support ticket dataset.
- Implemented TF-IDF text vectorization.
- Built a ticket category classification model.
- Built a sentiment classification model.
- Created a ticket prediction script.

Example prediction:

- Input: "I was charged twice for my order and need a refund immediately."
- Predicted category: Billing
- Predicted sentiment: Negative

### Day 4 – LLM, RAG and AI Agent

**LLM Integration**
- Integrated Ollama with Qwen 2.5 1