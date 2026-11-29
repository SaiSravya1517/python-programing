"""
AI Spam Email Detection
----------------------
Classifies messages as Spam or Ham using:
TF-IDF + Multinomial Naive Bayes
"""

import re
import csv
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Locate dataset in the same folder as this Python file
dataset_path = Path(__file__).parent / "SMSSpamCollection"

# Load dataset
texts = []
labels = []

with open(dataset_path, "r", encoding="utf-8") as file:
    reader = csv.reader(file, delimiter="\t")

    for row in reader:
        if len(row) >= 2:
            label = row[0].strip()
            message = "\t".join(row[1:]).strip()

            if label in ("ham", "spam"):
                labels.append(label)
                texts.append(message)

print(f"Dataset loaded successfully: {len(texts)} messages")


# Clean text
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " URL ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


texts = [clean_text(text) for text in texts]

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    texts,
    labels,
    test_size=0.25,
    random_state=42,
    stratify=labels
)

# Build machine learning pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
    ("classifier", MultinomialNB(alpha=0.5))
])

# Train model
model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)

print("\n" + "=" * 50)
print("      AI SPAM EMAIL DETECTION SYSTEM")
print("=" * 50)

print(f"\nAccuracy  : {accuracy_score(y_test, predictions):.4f}")
print(f"Precision : {precision_score(y_test, predictions, pos_label='spam', zero_division=0):.4f}")
print(f"Recall   : {recall_score(y_test, predictions, pos_label='spam', zero_division=0):.4f}")
print(f"F1 Score : {f1_score(y_test, predictions, pos_label='spam', zero_division=0):.4f}")

print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions, labels=["ham", "spam"]))

# Test new messages
test_messages = [
    "Congratulations! You won a free prize. Claim now!",
    "Hi, can you share the class notes with me?",
    "Earn instant cash. Click here to claim your reward!",
    "Let's meet at the library after college."
]

print("\nNew Message Predictions:")
print("-" * 50)

for message in test_messages:
    cleaned_message = clean_text(message)
    result = model.predict([cleaned_message])[0]
    probabilities = model.predict_proba([cleaned_message])[0]
    confidence = max(probabilities) * 100

    print(f"\nMessage: {message}")
    print(f"Prediction: {result.upper()}")
    print(f"Confidence: {confidence:.2f}%")

print("\nModel training and testing completed successfully!")
