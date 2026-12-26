# 🎬 Movie Review Sentiment Analyzer

An end-to-end NLP sentiment analysis web app that compares three models side by side—**Naive Bayes (TF-IDF)**, **ANN (`Embedding` + `Dense`)**, and **LSTM**—on movie reviews from the IMDb dataset.

## Features
- **3-Model Comparison:** Test any custom movie review against a classic ML baseline and two TensorFlow deep learning models in one click.
- **Confidence Scores:** Displays predicted sentiment (`Positive` / `Negative`) and confidence percentage for each model.
- **Short-Text Fix:** Uses `padding="pre"` for the LSTM at inference so short reviews aren't diluted by trailing padding tokens.
- **Interactive UI:** Built with Streamlit.

## Tech Stack
- **Language:** Python
- **Classic ML & NLP:** scikit-learn (`TfidfVectorizer`, `MultinomialNB`), regex preprocessing
- **Deep Learning:** TensorFlow / Keras (`Embedding`, `GlobalAveragePooling1D`, `Dense`, `LSTM`, `EarlyStopping`)
- **Web App:** Streamlit

## Project Structure
```text
sentiment-analyzer_project/
├── app.py
├── requirements.txt
├── README.md
└── saved_models/
    ├── nb_model.pkl
    ├── tfidf.pkl
    ├── tokenizer.pkl
    ├── ann_model.keras
    └── lstm_model.keras
```

## How to Run Locally
1. Clone this repository:
   ```bash
   git clone [https://github.com/dinesh-1318/sentiment-analyzer_project.git](https://github.com/dinesh-1318/sentiment-analyzer_project.git)
   cd sentiment-analyzer_project
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Launch the app:
   ```bash
   streamlit run app.py
   ```
4. Open `http://localhost:8501` in your browser and enter any movie review.

## What I Learned
- Building a reproducible NLP pipeline shared across both classic ML and deep learning models.
- Comparing bag-of-words (`TF-IDF` + Naive Bayes) against dense embeddings (ANN) and sequential context (LSTM).
- Debugging short-sentence prediction errors caused by post-padding zeros (`<PAD>`) and out-of-vocabulary (`<OOV>`) tokens.
