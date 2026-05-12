# ============================================
# FILE: main.py
# Improved Punjabi Sentiment Training Pipeline
# ============================================

import pandas as pd
import numpy as np
import re
import string
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    auc,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from sklearn.preprocessing import label_binarize

from sklearn.utils import resample

df = pd.read_csv("dataset.csv", encoding="utf-8", on_bad_lines="skip")

df.dropna(subset=["text", "label"], inplace=True)

def clean_text(text):

    text = str(text).lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+|https\S+", '', text)

    # Remove numbers
    text = re.sub(r'\d+', '', text)

    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    return text

df['text'] = df['text'].apply(clean_text)

# ============================================
# Label Mapping
# ============================================

def convert_label(x):

    x = str(x).strip().lower()

    positive = ['hope', 'joy', 'love']
    negative = ['anger', 'sadness', 'fear']

    if x in positive:
        return 1

    elif x in negative:
        return -1

    return 0

df['label'] = df['label'].apply(convert_label)

# ============================================
# Balance Dataset
# ============================================

positive = df[df.label == 1]
negative = df[df.label == -1]
neutral = df[df.label == 0]

max_size = max(len(positive), len(negative), len(neutral))

positive = resample(
    positive,
    replace=True,
    n_samples=max_size,
    random_state=42
)

negative = resample(
    negative,
    replace=True,
    n_samples=max_size,
    random_state=42
)

neutral = resample(
    neutral,
    replace=True,
    n_samples=max_size,
    random_state=42
)

df = pd.concat([positive, negative, neutral])

# ============================================
# Feature Extraction
# ============================================

vectorizer = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1,2)
)

X = vectorizer.fit_transform(df['text'])
y = df['label']

# ============================================
# Train Test Split
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ============================================
# Train Model
# ============================================

model = LogisticRegression(
    max_iter=500
)

model.fit(X_train, y_train)

# ============================================
# Predictions
# ============================================

y_pred = model.predict(X_test)

# ============================================
# Accuracy
# ============================================

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# ============================================
# Confusion Matrix
# ============================================

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d'
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig("confusion_matrix.png")

plt.show()

# ============================================
# Additional Evaluation Metrics
# ============================================

print("\n=== Additional Metrics ===")
print(f"Balanced Accuracy: {balanced_accuracy_score(y_test, y_pred)}")
print(f"Macro Precision: {precision_score(y_test, y_pred, average='macro')}")
print(f"Macro Recall: {recall_score(y_test, y_pred, average='macro')}")
print(f"Macro F1: {f1_score(y_test, y_pred, average='macro')}")

# ============================================
# ROC-AUC and Curve
# ============================================

y_test_bin = label_binarize(y_test, classes=[-1, 0, 1])
y_pred_prob = model.predict_proba(X_test)

roc_auc = roc_auc_score(y_test_bin, y_pred_prob, multi_class='ovr')
print(f"ROC-AUC (One-vs-Rest): {roc_auc}")

# Plot ROC Curve for each class
fpr = dict()
tpr = dict()
roc_auc_dict = dict()

for i in range(3):
    fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_pred_prob[:, i])
    roc_auc_dict[i] = auc(fpr[i], tpr[i])

plt.figure(figsize=(8, 6))
for i in range(3):
    plt.plot(fpr[i], tpr[i], label=f'Class {i-1} (AUC = {roc_auc_dict[i]:.2f})')

plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve (Multiclass One-vs-Rest)')
plt.legend()
plt.grid(True)
plt.show()

# ============================================
# Save Model
# ============================================

joblib.dump(model, "sentiment_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("\nModel Saved Successfully")

# ============================================
# Prediction Function
# ============================================

def predict_sentiment(text):

    text = clean_text(text)

    vector = vectorizer.transform([text])

    prediction = model.predict(vector)[0]

    if prediction == 1:
        return "Positive 😊"

    elif prediction == -1:
        return "Negative 😠"

    return "Neutral 😐"

# ============================================
# User Testing
# ============================================

while True:

    user_input = input("\nEnter Punjabi Text (exit to stop): ")

    if user_input.lower() == "exit":
        break

    result = predict_sentiment(user_input)

    print("Prediction:", result)