import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
import pickle

# ======================
# Load dataset
# ======================
@st.cache_data
def load_data():
    df = pd.read_csv("fake_news_200.csv")
    return df

# ======================
# Train model (cached so it runs only once)
# ======================
@st.cache_resource
def train_model(df):
    X = df["text"]
    y = df["label"]

    le = LabelEncoder()
    y = le.fit_transform(y)

    vectorizer = TfidfVectorizer(stop_words="english", max_features=500)
    X_vec = vectorizer.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_vec, y, test_size=0.2, random_state=42, stratify=y
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    return model, vectorizer, le, acc, y_test, y_pred

# ======================
# Main Streamlit UI
# ======================
st.title("📰 Fake News Detection App")

df = load_data()
model, vectorizer, le, acc, y_test, y_pred = train_model(df)

st.write(f"✅ Model trained with accuracy: **{acc:.2f}**")

# User input
st.subheader("🔎 Test with your own text")
user_input = st.text_area("Enter news content here:")

if st.button("Classify"):
    if user_input.strip() != "":
        vec_input = vectorizer.transform([user_input])
        prediction = model.predict(vec_input)[0]
        label = le.inverse_transform([prediction])[0]

        st.write(f"**Prediction:** {label}")
    else:
        st.warning("Please enter some text to classify.")

# ======================
# Confusion Matrix
# ======================
st.subheader("📊 Confusion Matrix")

cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots()
ax.matshow(cm, cmap="Blues")

for (i, j), val in np.ndenumerate(cm):
    plt.text(j, i, str(val), ha='center', va='center', color="black", fontsize=12)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title(f"Confusion Matrix (Acc: {acc:.2f})")
st.pyplot(fig)

