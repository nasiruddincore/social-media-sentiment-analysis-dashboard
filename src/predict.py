import pickle
from preprocess import clean_text, preprocess_text

model = pickle.load(open("models/model.pkl", "rb"))
vectorizer = pickle.load(open("models/vectorizer.pkl", "rb"))

def predict_sentiment(text):
    text = clean_text(text)
    text = preprocess_text(text)
    vec = vectorizer.transform([text])
    return model.predict(vec)[0]