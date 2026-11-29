"""
AI Spam Email Detection
----------------------
A machine learning project that classifies text messages as Spam or Ham.

Model: Multinomial Naive Bayes
Feature extraction: TF-IDF
"""

import re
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

# Sample dataset (demo only; replace with a larger real dataset)
data = [
    ("spam", "Congratulations! You won a free cash prize. Claim now."),
    ("spam", "Claim your free gift card today. Click the link now."),
    ("spam", "URGENT! You have won money. Call now to claim."),
    ("spam", "Get a free vacation package. Limited offer today"),
    ("spam", "Win a brand new phone. Register now"),
    ("spam", "You are selected for a cash reward. Claim your prize"),
    ("spam", "Exclusive offer! Buy now and get a huge discount"),
    ("spam", "Free entry in a prize draw. Reply immediately"),
    ("spam", "Earn money from home with this special opportunity"),
    ("spam", "Congratulations winner! Claim your reward now"),
    ("spam", "Lowest price offer available. Buy today"),
    ("spam", "Your free coupon is waiting. Redeem it now"),
    ("spam", "Get rich quickly with our investment opportunity"),
    ("spam", "Limited time deal. Click here to purchase"),
    ("spam", "You have been selected for a free lottery prize"),
    ("ham", "Hi, are we meeting for lunch today?"),
    ("ham", "Please send me the notes from yesterday's class"),
    ("ham", "I will reach home in about twenty minutes"),
    ("ham", "Can you call me when you are free?"),
    ("ham", "The meeting is scheduled for tomorrow morning"),
    ("ham", "Please remember to bring your notebook"),
    ("ham", "Thank you for helping me with the assignment"),
    ("ham", "I have completed the project report"),
    ("ham", "Are you coming to college today?"),
    ("ham", "Let's discuss the project after class"),
    ("ham", "Your appointment is confirmed for Monday"),
    ("ham", "I will share the documents with you"),
    ("ham", "Please check your email when you have time"),
    ("ham", "We are going to the library this evening"),
    ("ham", "Good morning, have a nice day")
]

# Separate messages and labels
texts = [message for label, message in data]
labels = [label for label, message in data]


def clean_text(text):
    """Normalize text before model prediction."""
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

print("=" * 50)
print("       AI SPAM EMAIL DETECTION SYSTEM")
print("=" * 50)

print(f"\nAccuracy  : {accuracy_score(y_test, predictions):.2f}")
print(f"Precision : {precision_score(y_test, predictions, pos_label='spam', zero_division=0):.2f}")
print(f"Recall   : {recall_score(y_test, predictions, pos_label='spam', zero_division=0):.2f}")
print(f"F1 Score : {f1_score(y_test, predictions, pos_label='spam', zero_division=0):.2f}")

print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions, labels=["ham", "spam"]))

# Test the model with new messages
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

print("\nDemo completed successfully!")
