# AI Spam Email Detection System

An NLP-based machine learning project that classifies text messages as Spam or Ham (Legitimate) using TF-IDF feature extraction and the Multinomial Naive Bayes algorithm.

## Overview

Spam messages often contain misleading offers, unwanted promotions, and suspicious content. This project uses Natural Language Processing (NLP) and machine learning to identify spam messages and distinguish them from legitimate communication.

## Technologies Used

- Python
- Scikit-learn
- NLP
- TF-IDF Vectorization
- Multinomial Naive Bayes
- Machine Learning

## Features

- Text preprocessing and normalization
- TF-IDF feature extraction
- Spam and legitimate message classification
- Model evaluation using multiple metrics
- Accuracy, Precision, Recall and F1-score
- Confusion matrix analysis
- Prediction on new messages

## Machine Learning Workflow

1. Data collection
2. Text preprocessing
3. Feature extraction using TF-IDF
4. Training using Multinomial Naive Bayes
5. Model evaluation
6. Prediction on unseen messages

## Project Structure

```text
python-programming/
│
├── spam_email_detection.py
└── README.md
```

## Installation

Install the required libraries:

```bash
pip install scikit-learn
```

## How to Run

```bash
python spam_email_detection.py
```

The program trains the model, evaluates its performance and predicts whether sample messages are spam or legitimate.

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

## Dataset Information

The current version uses a small sample dataset for demonstration and learning purposes.

The model's evaluation results on this sample dataset should not be interpreted as real-world spam detection performance.

## Future Improvements

- Use a larger real-world email dataset
- Improve text preprocessing
- Compare multiple machine learning algorithms
- Save and load trained models
- Build a web interface using Streamlit
- Improve performance on unseen email messages

## Author

**Lukka Sai Sravya**

Computer Science and Engineering Student

---

If you find this project useful, feel free to explore and contribute.
