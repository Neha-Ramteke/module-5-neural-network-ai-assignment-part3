# Part 3: NLP and Sequence Modeling Mini Project

## Project Overview

This project focuses on building a basic Natural Language Processing pipeline for customer support text classification.

The objective is to understand how text data is cleaned, converted into numerical form, and used for machine learning and sequence-based deep learning models.

The dataset contains customer support messages, and the goal is to classify each message into one of three sentiment classes:

1. positive
2. neutral
3. negative

---

## Problem Statement

Customer support teams receive large volumes of customer messages through different channels. Manually reading and classifying each message can be time-consuming.

This project builds an NLP-based classification pipeline that can automatically classify customer messages by sentiment.

This type of model can help businesses identify dissatisfied customers, prioritize urgent cases, and understand customer experience trends.

---

## Dataset Description

The dataset used in this project is:

`customer_support_text_classification.csv`

Important columns include:

- `customer_message`: Input text message from the customer
- `sentiment_label`: Target variable containing positive, neutral, or negative sentiment
- `channel`: Source channel of the customer ticket
- `word_count`: Text length indicator
- `urgent_flag`: Binary indicator for urgency

---

## Task 1: Dataset Understanding

The dataset was explored to understand its structure and target variable.

The following checks were performed:

1. Number of records
2. Column names and data types
3. Missing value check
4. Target labels/classes
5. Sample customer messages
6. Average text length
7. Class distribution

The target column is `sentiment_label`, and the input text column is `customer_message`.

This is a supervised multi-class text classification problem.

---

## Task 2: Text Preprocessing

The customer messages were cleaned and prepared for NLP modelling.

The preprocessing steps included:

1. Lowercasing text
2. Removing URLs
3. Removing punctuation and special characters
4. Removing numbers
5. Removing extra spaces
6. Tokenization
7. Removing stopwords
8. Encoding target labels
9. Padding and truncating sequences for sequence models

Text preprocessing helps reduce noise and makes the text suitable for machine learning models.

---

## Task 3: Text Vectorization

Machine learning models cannot directly understand raw text. Therefore, text must be converted into numerical format.

Two vectorization approaches were used:

### TF-IDF Vectorization

TF-IDF converts each message into a numerical vector based on word importance.

Words that are frequent in a message but not too common across all messages receive higher importance.

TF-IDF is useful for traditional machine learning models such as Logistic Regression and Naive Bayes.

### Tokenizer-Based Sequences

Tokenizer-based vectorization converts each word into an integer based on a vocabulary.

The sequences are padded or truncated to a fixed length.

This approach is useful for deep learning sequence models such as RNN, LSTM, and GRU because it preserves word order.

---

## Task 4: Baseline Model

A baseline machine learning model was built using:

`Logistic Regression with TF-IDF`

The model was evaluated using:

1. Accuracy
2. Precision
3. Recall
4. F1-score
5. Confusion matrix

The baseline model provides a simple reference point for comparing more advanced sequence-based models.

---

## Task 5: Sequence Model or Conceptual Architecture

A sequence-based model using LSTM was designed for sentiment classification.

The architecture includes:

1. Input sequence
2. Embedding layer
3. LSTM layer
4. Dense layer
5. Softmax output layer

The input text is first converted into sequences of word indices. The embedding layer converts these indices into dense vectors. The LSTM layer processes the sequence and learns context and word order. The output layer predicts one of the three sentiment classes.

The loss function used is sparse categorical cross-entropy because the task is multi-class classification with integer-encoded labels.

Accuracy is used as the main evaluation metric, along with precision, recall, F1-score, and confusion matrix.

---

## Task 6: Attention and Transformer Reflection

The project also includes a conceptual reflection on modern NLP architectures.

### Why RNNs Struggle with Long-Term Dependencies

RNNs process text word by word. In long sequences, information from earlier words may become weaker or forgotten. This makes it difficult for RNNs to capture long-term dependencies.

### How LSTMs Help with Memory

LSTMs use memory cells and gates to decide what information should be remembered, updated, or forgotten. This helps them preserve important information for longer sequences.

### What Attention Solves

Attention allows the model to focus on the most important words in a sentence. It helps the model avoid compressing the entire sentence into one fixed representation.

### Why Transformers are Important

Transformers use attention mechanisms to understand relationships between words across the full text. They can process text more efficiently than RNNs and are the foundation of modern NLP and Generative AI systems.

---

## Results

The project generates the following outputs:

- Model evaluation results
- Classification report
- Confusion matrix
- Sample sentiment predictions

These outputs are saved in the `results/` folder.

Expected result files:

```text
results/
├── model_evaluation.csv
└── sample_predictions.txt