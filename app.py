# ============================================
# FILE: app.py
# Advanced Streamlit Punjabi Sentiment App
# ============================================

import streamlit as st
import pandas as pd
import re
import string
import joblib
import matplotlib.pyplot as plt

# ============================================
# Page Config
# ============================================

st.set_page_config(
    page_title="Punjabi Sentiment Analyzer",
    layout="wide"
)

# ============================================
# Load Model
# ============================================

model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# ============================================
# Text Cleaning
# ============================================

def clean_text(text):

    text = str(text).lower()

    text = re.sub(r"http\S+|www\S+|https\S+", '', text)

    text = re.sub(r'\d+', '', text)

    text = text.translate(
        str.maketrans('', '', string.punctuation)
    )

    text = re.sub(r'\s+', ' ', text).strip()

    return text

# ============================================
# Predict Function
# ============================================

def predict_sentiment(text):

    cleaned = clean_text(text)

    vector = vectorizer.transform([cleaned])

    prediction = model.predict(vector)[0]

    if prediction == 1:
        return "Positive 😊", 1

    elif prediction == -1:
        return "Negative 😠", -1

    return "Neutral 😐", 0

# ============================================
# UI
# ============================================

st.title("🧠 Punjabi Sentiment Analysis")

st.markdown("""
Analyze Punjabi text sentiment using NLP & Machine Learning
""")

# ============================================
# Sidebar
# ============================================

st.sidebar.title("📊 Dashboard")

sentiments = {
    "Positive": 40,
    "Negative": 25,
    "Neutral": 35
}

fig, ax = plt.subplots()

ax.bar(
    sentiments.keys(),
    sentiments.values()
)

st.sidebar.pyplot(fig)

# ============================================
# Input Area
# ============================================

user_input = st.text_area(
    "✍️ Enter Punjabi Text",
    height=200
)

# ============================================
# Analyze Button
# ============================================

if st.button("Analyze Sentiment"):

    if user_input.strip() != "":

        result, value = predict_sentiment(user_input)

        st.success(f"Prediction: {result}")

        # Confidence Score

        probability = model.predict_proba(
            vectorizer.transform([clean_text(user_input)])
        )

        confidence = max(probability[0]) * 100

        st.info(f"Confidence: {confidence:.2f}%")

    else:
        st.warning("Please enter text")

# ============================================
# Batch Prediction
# ============================================

st.header("📂 Upload CSV File")

uploaded_file = st.file_uploader(
    "Upload CSV",
    type=["csv"]
)

if uploaded_file:

    data = pd.read_csv(uploaded_file, on_bad_lines='skip')

    if "text" in data.columns:

        predictions = []

        for text in data["text"]:

            result, _ = predict_sentiment(text)

            predictions.append(result)

        data["Prediction"] = predictions

        st.write(data)

        csv = data.to_csv(index=False)

        st.download_button(
            "Download Results",
            csv,
            "predictions.csv",
            "text/csv"
        )

    else:
        st.error("CSV must contain 'text' column")