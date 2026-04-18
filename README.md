# Spam Detection using SVM

## Overview

This project is a simple machine learning application that classifies messages as spam or not spam (ham). It uses a Support Vector Machine (SVM) model along with TF-IDF vectorization to process and classify text data.

The goal of this project was not just to build a working classifier, but to understand the complete workflow of a machine learning pipeline, including preprocessing, model training, evaluation, and tuning.

---

## Problem Statement

Given a text message, the model predicts whether it is:

* Spam
* Not Spam (Ham)

This is a binary classification problem commonly seen in real-world applications like email filtering and messaging platforms.

---

## Dataset

The project uses the SMS Spam Collection dataset, which contains labeled messages categorized as spam or ham.

Typical structure:

* `label`: spam or ham
* `message`: the actual text content

---

## Approach

### 1. Data Preprocessing

* Selected relevant columns from the dataset
* Renamed columns for clarity
* Converted labels:

  * `spam` → 1
  * `ham` → 0

---

### 2. Text Vectorization

Since machine learning models cannot work directly with text, the messages were converted into numerical form using TF-IDF (Term Frequency – Inverse Document Frequency).

This step transforms each message into a vector representing the importance of words across the dataset.

---

### 3. Model Training

A Support Vector Machine (SVM) classifier was used as the main model.

Initial training was done using default parameters to establish a baseline performance.

---

### 4. Model Tuning

Grid Search with cross-validation was applied to find the best hyperparameters for the model.

Parameters tuned:

* `C`
* `kernel`

This helped improve the model’s performance and balance between precision and recall.

---

### 5. Evaluation

The model was evaluated using:

* Accuracy
* Precision
* Recall
* F1-score
* Confusion Matrix

Special attention was given to spam detection performance to ensure minimal false negatives.

---

## Results

Baseline model:

* High accuracy (~98%)
* Perfect recall for spam
* Slightly higher false positives

After tuning:

* Improved precision for spam
* Reduced false positives
* Slight trade-off in recall, but still very high

This shows how hyperparameter tuning can refine model behavior rather than just increasing accuracy.

---

## Key Learnings

* Machine learning models require proper preprocessing pipelines
* TF-IDF is essential for handling text data
* SVM performs well on high-dimensional datasets like text
* Grid Search helps fine-tune model performance
* Accuracy alone is not a sufficient metric; precision and recall provide deeper insights

---

## Future Improvements

* Experiment with other models such as Logistic Regression and Random Forest
* Use advanced text representations (e.g., word embeddings)
* Deploy the model as a web application for real-time predictions
* Handle class imbalance more explicitly if needed

---

## How to Run

1. Install dependencies
2. Run the training script
3. Launch the Streamlit app
4. Enter a message to classify

---

## Conclusion

This project demonstrates a complete end-to-end machine learning workflow for text classification. It highlights the importance of preprocessing, model selection, and evaluation in building a reliable classifier.
