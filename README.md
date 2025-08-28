
# 📰 Fake News Detection App

This project is a **Machine Learning application** that detects whether a news article is **Real or Fake** using **TF-IDF Vectorization** and a **Logistic Regression classifier**.  
It also provides a **Streamlit web app** for interactive testing.

---

## 🚀 Features
- Train a Fake News classifier on a small dataset (`fake_news_200.csv`).
- Text preprocessing with **TF-IDF Vectorizer**.
- Classification using **Logistic Regression**.
- Interactive **Streamlit app** for:
  - Classifying custom text.
  - Viewing **confusion matrix**.
  - Checking model accuracy.

---

## 🛠️ Installation

Clone the repository and install requirements:

```bash
git clone https://github.com/your-username/fake-news-detection.git
cd fake-news-detection
pip install -r requirements.txt
````

---

## 📂 Project Structure

```
fake-news-detection/
│
├── fake_news_200.csv        # Dataset (200 news samples)
├── app.py                   # Streamlit app
├── model_training.ipynb     # Jupyter notebook for training & testing
├── requirements.txt         # Python dependencies
└── README.md                # Project documentation
```

---

## ▶️ Run the App

Start the Streamlit app:

```bash
streamlit run app.py
```

This will open a local browser window at `http://localhost:8501`.

---

## 📊 Example Output

* Model Accuracy: **\~0.85**
* Confusion Matrix (visualized in app)
* Sample prediction:

```
Input: "Government announces new education reform with free scholarships."
Prediction: Real
```

---

## 📦 Requirements

* Python 3.9+
* pandas
* numpy
* scikit-learn
* matplotlib
* streamlit

Install with:

```bash
pip install -r requirements.txt
```

---

## 💡 Future Improvements

* Use **deep learning models (LSTM/BERT)** for better accuracy.
* Deploy app to **Streamlit Cloud / Hugging Face Spaces**.
* Support for larger datasets.

---

## 👨‍💻 Author

Developed by **\[KISHORE HUI]** ✨

```
