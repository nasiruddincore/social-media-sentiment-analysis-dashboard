import pandas as pd
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from preprocess import clean_text, preprocess_text

# -------------------------------
# Load dataset
# -------------------------------
df = pd.read_csv("data/sample_data.csv")

# -------------------------------
# Preprocessing
# -------------------------------
df['clean'] = df['text'].apply(clean_text)
df['processed'] = df['clean'].apply(preprocess_text)

# -------------------------------
# Feature extraction (IMPORTANT)
# -------------------------------
vectorizer = TfidfVectorizer(
    ngram_range=(1,2),
    min_df=2   # remove weak/noisy words
)
X = vectorizer.fit_transform(df['processed'])

y = df['sentiment']

# -------------------------------
# Model
# -------------------------------
model = LogisticRegression(max_iter=200)
model.fit(X, y)

# -------------------------------
# Save model
# -------------------------------
pickle.dump(model, open("models/model.pkl", "wb"))
pickle.dump(vectorizer, open("models/vectorizer.pkl", "wb"))

print("✅ Model trained and saved successfully!")