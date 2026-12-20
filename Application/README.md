# Sequence Classification for Abbreviation and Long-Form Detection

## Project Overview

This project explores deep learning and machine learning approaches for identifying abbreviations and their corresponding long forms in text using token-level sequence classification.

The objective is to classify individual tokens into predefined categories, enabling the identification of abbreviations, the beginning of their expanded forms, and the remaining tokens in a sentence.

The project compares multiple approaches, ranging from traditional machine learning models to transformer-based architectures and CNN-based sequence classification.

## Dataset

- **Dataset:** PLOD-CW
- **Source:** [Hugging Face Datasets](https://huggingface.co/datasets/surrey-nlp/PLOD-CW)
- **Task:** Token-level sequence labelling
- **Labels:**
  - `B-AC`: Beginning of an abbreviation
  - `B-LF`: Beginning of a long form
  - `I-LF`: Inside a long form
  - `B-O`: Other tokens

## Experiments

Four experimental approaches were explored:

### Experiment 1: Traditional Machine Learning

- TF-IDF feature extraction
- Linear Support Vector Machine (SVM)
- Random Forest classification
- Token and part-of-speech features

### Experiment 2: Transformer Embeddings with Recurrent Networks

- BERT (`bert-base-cased`) contextual embeddings
- Bidirectional LSTM (BiLSTM)
- Bidirectional GRU (BiGRU)
- Sequence classification evaluation

### Experiment 3: Transformer-Based Classification

- ALBERT (`albert-base-v2`)
- BERT (`bert-base-cased`)
- Feedforward classification layers
- Comparison of contextual representations

### Experiment 4: CNN-Based Sequence Classification

- GloVe and spaCy word embeddings
- Convolutional Neural Network (CNN)
- Hyperparameter optimisation using Keras Tuner
- Batch normalisation experiments
- CNN and BiLSTM hybrid architecture
- Bayesian hyperparameter optimisation

## Exploratory Data Analysis

The visualisation notebooks investigate:

- Token length and word frequency distributions
- Part-of-speech tag distributions
- Named entity label distributions
- Relationships between POS and NER tags
- Word clouds and frequent bigrams
- Principal Component Analysis (PCA)
- Cramér's V association analysis

The analysis also highlights class imbalance across the sequence labels, an important consideration when interpreting model performance.

## Application

The project includes an interactive application built using:

- **Streamlit:** User interface
- **FastAPI:** Prediction API
- **TensorFlow / Keras:** CNN model implementation
- **GloVe:** Pre-trained word embeddings
- **Scikit-learn:** PCA preprocessing
- **NLTK:** Tokenisation

Users can enter text and obtain token-level predictions identifying abbreviations and long-form components.

The FastAPI application exposes a `/predict` endpoint, while the Streamlit interface provides a text input and prediction display.

## Testing

The application includes API tests covering:

- Word embedding generation
- Empty input handling
- Prediction output
- Unknown words
- Interaction logging

An additional application testing notebook explores sequential and concurrent API requests and response performance.

## Repository Structure

```text
Sequence-Classification-NLP/
│
├── Experiments/
│   ├── Experiment1.ipynb
│   ├── Experiment2.ipynb
│   ├── Experiment3.ipynb
│   ├── Experiment4.ipynb
│   ├── Visualisation1.ipynb
│   ├── Visualisation2.ipynb
│   └── requirements.txt
│
├── Application/
│   ├── app.py
│   ├── model/
│   │   └── cnn_glove.weights.h5
│   ├── application_testing.ipynb
│   ├── Dockerfile
│   ├── requirements.txt
│   └── tests/
│       └── test_main.py
│
└── README.md
```

## Key Considerations

- The dataset contains an imbalanced distribution of sequence labels.
- Accuracy alone may not reflect performance on less frequent abbreviation and long-form categories.
- Evaluation should consider class-wise precision, recall and F1-score.
- The application uses a fixed maximum sequence length of 50 tokens.

## Technologies

Python | TensorFlow | Keras | PyTorch | Hugging Face Transformers | GloVe | Scikit-learn | NLTK | FastAPI | Streamlit | Docker