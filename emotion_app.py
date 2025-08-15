import nltk
from nltk.corpus import stopwords

try:
    stopwords.words('english')
except LookupError:
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
    nltk.download('stopwords', quiet=True)

import streamlit as st
import pickle
import string
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

# Load model and vectorizer
with open("text_emotion_model.pkl", "rb") as f:
    data = pickle.load(f)

vectorizer = data["vectorizer"]
model = data["model"]
emotion_mapping = data["emotion_mapping"]
reverse_mapping = {v: k for k, v in emotion_mapping.items()}

# Preprocessing functions
def remove_punc(txt):
    return txt.translate(str.maketrans('', '', string.punctuation))

def remove_numbers(txt):
    return ''.join([ch for ch in txt if not ch.isdigit()])

def remove_emojis(txt):
    return ''.join([ch for ch in txt if ch.isascii()])

stop_words = set(stopwords.words('english'))
def remove_stopwords(txt):
    words = word_tokenize(txt)
    return ' '.join([w for w in words if w not in stop_words])

def preprocess(text):
    text = text.lower()
    text = remove_punc(text)
    text = remove_numbers(text)
    text = remove_emojis(text)
    text = remove_stopwords(text)
    return text

# Streamlit UI
st.title("🎭 Text Emotion Detector by Ameya")
st.markdown("Enter a sentence and find out the *emotion* behind it!")

# User input
user_text = st.text_area("Enter your sentence here 👇", height=150)

# Predict button
if st.button("Predict Emotion"):

    if user_text.strip() == "":
        st.warning("⚠️ Please enter some text before predicting.")
    else:
        cleaned = preprocess(user_text)
        vectorized = vectorizer.transform([cleaned])
        prediction = model.predict(vectorized)[0]
        emotion = reverse_mapping[prediction]

        st.success(f"*Predicted Emotion:* {emotion.upper()} 🎯")


