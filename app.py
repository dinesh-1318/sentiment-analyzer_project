import re
import pickle
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

MAX_LEN = 200

@st.cache_resource
def load_all():
    with open("saved_models/nb_model.pkl", "rb") as f:
        nb_model = pickle.load(f)
    with open("saved_models/tfidf.pkl", "rb") as f:
        tfidf = pickle.load(f)
    with open("saved_models/tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    ann_model = load_model("saved_models/ann_model.keras")
    lstm_model = load_model("saved_models/lstm_model.keras")
    return nb_model, tfidf, tokenizer, ann_model, lstm_model

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    return re.sub(r"\s+", " ", text).strip()

st.set_page_config(page_title="Movie Review Sentiment Analyzer", page_icon="🎬")
st.title("🎬 Movie Review Sentiment Analyzer")
st.write("Compare predictions from **Naive Bayes (TF-IDF)**, **ANN**, and **LSTM**.")

nb_model, tfidf, tokenizer, ann_model, lstm_model = load_all()

review = st.text_area("Enter a movie review:", placeholder="The movie was so lovable and feel good to watch!")

if st.button("Analyze Sentiment"):
    if not review.strip():
        st.warning("Please enter a review first.")
    else:
        cleaned = clean_text(review)

        # Naive Bayes
        nb_prob = nb_model.predict_proba(tfidf.transform([cleaned]))[0][1]

        # ANN & LSTM (use padding="pre" so short reviews stay at the end for LSTM)
        seq = tokenizer.texts_to_sequences([cleaned])
        pad_post = pad_sequences(seq, maxlen=MAX_LEN, padding="post", truncating="post")
        pad_pre = pad_sequences(seq, maxlen=MAX_LEN, padding="pre", truncating="pre")

        ann_prob = float(ann_model.predict(pad_post, verbose=0)[0][0])
        lstm_prob = float(lstm_model.predict(pad_pre, verbose=0)[0][0])

        col1, col2, col3 = st.columns(3)
        for col, name, prob in [
            (col1, "Naive Bayes", nb_prob),
            (col2, "ANN", ann_prob),
            (col3, "LSTM", lstm_prob),
        ]:
            label = "Positive" if prob >= 0.5 else "Negative"
            confidence = prob if prob >= 0.5 else (1 - prob)
            col.metric(name, label, f"{confidence:.1%} confidence")
