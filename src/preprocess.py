import re
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords')

# Keep negation words
NEGATIONS = {"not", "no", "nor", "never"}

stop_words = set(stopwords.words('english')) - NEGATIONS


# -------------------------------
# Expand contractions
# -------------------------------
def expand_contractions(text):
    text = text.lower()
    text = re.sub(r"won't", "will not", text)
    text = re.sub(r"can't", "can not", text)
    text = re.sub(r"n't", " not", text)
    text = re.sub(r"'re", " are", text)
    text = re.sub(r"'s", " is", text)
    text = re.sub(r"'d", " would", text)
    text = re.sub(r"'ll", " will", text)
    text = re.sub(r"'ve", " have", text)
    text = re.sub(r"'m", " am", text)
    return text


# -------------------------------
# Clean text
# -------------------------------
def clean_text(text):
    text = expand_contractions(text)
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# -------------------------------
# Handle negation patterns
# -------------------------------
def handle_negation(words):
    new_words = []
    negate = False

    for word in words:
        if word in ["not", "no"]:
            negate = True
            continue

        if negate:
            new_words.append("not_" + word)   # no money → not_money
            negate = False
        else:
            new_words.append(word)

    return new_words


# -------------------------------
# Final preprocessing
# -------------------------------
def preprocess_text(text):
    words = text.split()

    # remove stopwords but keep negation words
    words = [w for w in words if w not in stop_words]

    # apply negation transformation
    words = handle_negation(words)

    return " ".join(words)