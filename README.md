# Sequence Classification for Abbreviation and Long-Form Detection

## Project Overview

This project explores Natural Language Processing (NLP) techniques for identifying abbreviations and their corresponding long forms in text using token-level sequence classification.

The work compares traditional machine learning approaches, transformer-based representations, and deep learning architectures to investigate their effectiveness in recognising abbreviations and long-form expressions.

## Dataset

The project uses the **PLOD-CW dataset** from Hugging Face:

`surrey-nlp/PLOD-CW`

The task is token-level sequence labelling with four labels:

| Label | Description |
|---|---|
| B-AC | Beginning of an abbreviation |
| B-LF | Beginning of a long form |
| I-LF | Inside a long form |
| B-O | Other tokens |

## Experiments

The project is organised into four experiments.

### Experiment 1: Traditional Machine Learning

- TF-IDF feature extraction
- Linear Support Vector Machine (SVM)
- Random Forest classification
- Token-level and linguistic features

### Experiment 2: Transformer Embeddings with Recurrent Networks

- BERT (`bert-base-cased`) embeddings
- Bidirectional LSTM
- Bidirectional GRU
- Sequence classification

### Experiment 3: Transformer-Based Classification

- ALBERT (`albert-base-v2`)
- BERT (`bert-base-cased`)
- Feedforward classification architectures
- Comparison of transformer representations

### Experiment 4: Deep Learning and Hyperparameter Optimisation

- GloVe and word embedding representations
- Convolutional Neural Networks (CNN)
- Batch normalisation
- CNN-BiLSTM hybrid architecture
- Keras Tuner and Bayesian optimisation

## Exploratory Data Analysis

The project includes exploratory analysis of:

- Token length distributions
- Frequent words and bigrams
- Part-of-speech and entity label distributions
- POS and label relationships
- Word clouds and heatmaps
- PCA-based visualisation
- Cramér's V association analysis

## Application

An application is included in the `Application` directory.

It contains:
- Streamlit-based text input interface
- FastAPI prediction endpoint
- GloVe-based word embeddings
- PCA-based feature transformation
- CNN-based sequence prediction
- Prediction logging
- Automated tests

A Dockerfile is also included for containerisation.

## Repository Structure

```text
.
├── Application/
│   ├── model/
│   ├── tests/
│   ├── app.py
│   ├── Dockerfile
│   ├── requirements.txt
│   └── README.md
├── Experiments/
│   ├── Experiment1.ipynb
│   ├── Experiment2.ipynb
│   ├── Experiment3.ipynb
│   ├── Experiment4.ipynb
│   ├── Visualisation1.ipynb
│   ├── Visualisation2.ipynb
│   └── requirements.txt
└── README.md
```

## Technologies

- Python
- TensorFlow and Keras
- PyTorch
- Hugging Face Transformers
- GloVe embeddings
- Scikit-learn
- NLTK
- FastAPI
- Streamlit
- Docker
- Jupyter Notebook

## Project Focus

The project investigates different approaches to sequence labelling for abbreviation and long-form detection, comparing traditional machine learning, contextual transformer embeddings, and deep learning architectures.

