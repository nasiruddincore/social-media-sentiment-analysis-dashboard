import os
import pickle
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# -------------------------------
# 🔧 Disable pyarrow
# -------------------------------
os.environ["PANDAS_REQUIRE_PYARROW"] = "0"

# -------------------------------
# 📁 PATH SETUP
# -------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "models", "model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "models", "vectorizer.pkl")
DATA_PATH = os.path.join(BASE_DIR, "data", "sample_data.csv")

# -------------------------------
# 🚨 CHECK MODEL
# -------------------------------
if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
    st.error("Model not found. Run: python src/train.py")
    st.stop()

# -------------------------------
# 📦 LOAD MODEL
# -------------------------------
model = pickle.load(open(MODEL_PATH, "rb"))
vectorizer = pickle.load(open(VECTORIZER_PATH, "rb"))

# -------------------------------
# 🎨 PAGE CONFIG (STANDARD SIZE)
# -------------------------------
st.set_page_config(
    page_title="Sentiment Dashboard",
    layout="centered"   # ✅ FIXED SIZE
)

st.title("📊 Sentiment Analysis Dashboard")

# -------------------------------
# 🔍 INPUT + RESULT (COMPACT)
# -------------------------------
st.subheader("Analyze Text")

col1, col2 = st.columns([3, 1])

with col1:
    user_input = st.text_area("Enter text:", height=100)

with col2:
    st.write("Processed:", vectorizer.build_analyzer()(user_input))
    analyze = st.button("Analyze")

if analyze:
    if user_input.strip() == "":
        st.warning("Enter text")
    else:
        vec = vectorizer.transform([user_input])
        prediction = model.predict(vec)[0]

        if prediction == "positive":
            st.success(f"😊 {prediction}")
        elif prediction == "negative":
            st.error(f"😡 {prediction}")
        else:
            st.info(f"😐 {prediction}")

# -------------------------------
# 📂 DATASET PREVIEW (SMALL)
# -------------------------------
st.subheader("Dataset Preview")

if os.path.exists(DATA_PATH):
    df = pd.read_csv(DATA_PATH)

    # show only few rows (compact)
    st.text(df.head(5).to_string())

else:
    st.warning("Dataset not found")

# -------------------------------
# 📊 VISUALIZATION (SIDE BY SIDE)
# -------------------------------
if os.path.exists(DATA_PATH):

    st.subheader("Sentiment Analysis")

    col1, col2 = st.columns(2)

    counts = df['sentiment'].value_counts()

    # Bar Chart
    with col1:
        fig, ax = plt.subplots(figsize=(4,3))
        counts.plot(kind='bar', ax=ax)
        ax.set_title("Count")
        st.pyplot(fig)

    # Pie Chart
    with col2:
        fig2, ax2 = plt.subplots(figsize=(4,3))
        counts.plot(kind='pie', autopct='%1.1f%%', ax=ax2)
        ax2.set_ylabel("")
        st.pyplot(fig2)

# -------------------------------
# 📈 INSIGHTS (COMPACT CARDS)
# -------------------------------
if os.path.exists(DATA_PATH):

    st.subheader("Insights")

    total = len(df)
    pos = (df['sentiment'] == 'positive').sum()
    neg = (df['sentiment'] == 'negative').sum()
    neu = (df['sentiment'] == 'neutral').sum()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total", total)
    c2.metric("Positive", pos)
    c3.metric("Negative", neg)
    c4.metric("Neutral", neu)

    if neg > pos:
        st.error("Negative sentiment is higher")
    else:
        st.success("Overall sentiment is positive")

# -------------------------------
# 📌 FOOTER
# -------------------------------
st.markdown("---")
st.caption("ML Sentiment Dashboard | Streamlit Project")