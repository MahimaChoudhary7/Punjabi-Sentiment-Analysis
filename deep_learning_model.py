# ============================================
# FILE: deep_learning_model.py
# LSTM Deep Learning Model
# ============================================

import pandas as pd
import re
import string
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical

from tensorflow.keras.models import Sequential

from tensorflow.keras.layers import (
    Embedding,
    LSTM,
    Dense,
    Dropout
)

# ============================================
# Load Dataset
# ============================================

df = pd.read_csv("dataset.csv", encoding="utf-8", on_bad_lines="skip")

# ============================================
# Clean Text
# ============================================

def clean_text(text):

    text = str(text).lower()

    text = re.sub(r"http\S+", '', text)

    text = re.sub(r'\d+', '', text)

    text = text.translate(
        str.maketrans('', '', string.punctuation)
    )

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
        return 2  # positive

    elif x in negative:
        return 0  # negative

    return 1  # neutral

df['label'] = df['label'].apply(convert_label)

# ============================================
# Encode Labels
# ============================================

encoder = LabelEncoder()

df['label'] = encoder.fit_transform(df['label'])

# Convert to categorical
y = to_categorical(df['label'])

# ============================================
# Tokenization
# ============================================

tokenizer = Tokenizer(num_words=10000)

tokenizer.fit_on_texts(df['text'])

X = tokenizer.texts_to_sequences(df['text'])

X = pad_sequences(
    X,
    maxlen=100
)

# y = df['label']  # remove this

# ============================================
# Split
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ============================================
# Build LSTM
# ============================================

model = Sequential()

model.add(
    Embedding(
        input_dim=10000,
        output_dim=128,
        input_length=100
    )
)

model.add(LSTM(128))

model.add(Dropout(0.5))

model.add(Dense(64, activation='relu'))

model.add(Dense(3, activation='softmax'))

# ============================================
# Compile
# ============================================

model.compile(
    loss='categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

# ============================================
# Train
# ============================================

model.fit(
    X_train,
    y_train,
    epochs=8,
    batch_size=32,
    validation_data=(X_test, y_test)
)

# ============================================
# Evaluate Model
# ============================================

loss, accuracy = model.evaluate(X_test, y_test)

print(f"Test Loss: {loss}")
print(f"Test Accuracy: {accuracy}")

# ============================================
# Save Model
# ============================================

model.save("lstm_model.h5")

print("Deep Learning Model Saved")