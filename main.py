# ===============================
# 1. Import Libraries
# ===============================
import pandas as pd
import numpy as np
import re
import gradio as gr
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

print("Loading dataset...")

# ===============================
# 2. Load Dataset
# ===============================
fake = pd.read_csv("Fake.csv")
real = pd.read_csv("True.csv")

fake["label"] = 0
real["label"] = 1

data = pd.concat([fake, real], axis=0)
data = data.sample(frac=1).reset_index(drop=True)

# ===============================
# 3. Clean Text
# ===============================
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\W', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text

data["text"] = data["text"].apply(clean_text)

# ===============================
# 4. Train Model
# ===============================
X = data["text"]
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

vectorizer = TfidfVectorizer(max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)

# ===============================
# 5. Evaluate Model
# ===============================
pred = model.predict(X_test_vec)

print("Accuracy:", accuracy_score(y_test, pred))
print("\nClassification Report:\n")
print(classification_report(y_test, pred))

print("\nModel Training Completed Successfully 🎉")

# ===============================
# 6. Real-Time Prediction Function
# ===============================
def predict_news(news):
    news = clean_text(news)
    news_vec = vectorizer.transform([news])
    
    prediction = model.predict(news_vec)[0]
    probability = model.predict_proba(news_vec)[0]
    
    if prediction == 1:
        return f"🟢 REAL NEWS\nConfidence: {max(probability)*100:.2f}%"
    else:
        return f"🔴 FAKE NEWS\nConfidence: {max(probability)*100:.2f}%"

# ===============================
# 7. Launch Web App
# ===============================
interface = gr.Interface(
    fn=predict_news,
    inputs=gr.Textbox(lines=5, placeholder="Enter news article here..."),
    outputs="text",
    title="🧠 AI Fake News Detection System",
    description="Enter any news text to check whether it is Real or Fake in real-time."
)

interface.launch()
