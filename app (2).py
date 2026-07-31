import streamlit as st
import joblib
import re
import nltk
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from PIL import Image

nltk.download('stopwords', quiet=True)
from nltk.corpus import stopwords
stop_words = set(stopwords.words('english'))

# Load model and vectorizer
model = joblib.load('model.pkl')
vectorizer = joblib.load('tfidf.pkl')

# Page Config
st.set_page_config(page_title="Amazon Sentiment Analysis", layout="wide")

# Sidebar Navigation
st.sidebar.title("📊 Navigation")
page = st.sidebar.radio("Go to", ["Home", "Data Overview", "Sentiment Predictor"])

# Text cleaning - same as notebook, no function
def clean_input(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    words = [w for w in text.split() if w not in stop_words and len(w) > 2]
    return " ".join(words)

# PAGE 1: HOME
if page == "Home":
    st.title("🛒 Amazon Reviews Sentiment Analysis")
    st.write("""
    This project analyzes Amazon customer reviews to predict whether the sentiment is **Positive** or **Negative**.
    Built using **TF-IDF + Logistic Regression** and deployed with **Streamlit**.
    """)

    st.subheader("Project Workflow")
    st.markdown("""
    1. **Data Cleaning**: Removed URLs, punctuation, stopwords
    2. **Vectorization**: Used TF-IDF to convert text to numbers
    3. **Modeling**: Trained Logistic Regression & Naive Bayes
    4. **Deployment**: Interactive dashboard to predict new reviews
    """)

    st.image("https://miro.medium.com/v2/resize:fit:1400/1*E5QlR4P5Q5Q5Q5Q5Q5Q5Q.png", caption="NLP Pipeline")

# PAGE 2: DATA OVERVIEW
elif page == "Data Overview":
    st.title("📈 Data Overview")

    st.subheader("Class Distribution")
    # Dummy chart - replace with your actual counts
    counts = pd.Series([1200, 800], index=['positive', 'negative'])
    fig, ax = plt.subplots()
    counts.plot(kind='bar', color=['green', 'red'], ax=ax)
    plt.ylabel("Number of Reviews")
    st.pyplot(fig)

    st.subheader("WordClouds")
    col1, col2 = st.columns(2)

    with col1:
        st.write("**Positive Reviews**")
        try:
            img1 = Image.open("data/positive_wc.png")
            st.image(img1)
        except:
            st.write("Add positive_wc.png in data folder")

    with col2:
        st.write("**Negative Reviews**")
        try:
            img2 = Image.open("data/negative_wc.png")
            st.image(img2)
        except:
            st.write("Add negative_wc.png in data folder")

# PAGE 3: SENTIMENT PREDICTOR
elif page == "Sentiment Predictor":
    st.title("🤖 Sentiment Predictor")
    st.write("Enter an Amazon review and the model will predict sentiment")

    user_input = st.text_area("Enter Review Here:", height=150)

    if st.button("Predict Sentiment"):
        if user_input.strip() == "":
            st.warning("Please enter some text")
        else:
            # 1. Clean
            cleaned = clean_input(user_input)
            # 2. Vectorize
            vec = vectorizer.transform([cleaned])
            # 3. Predict
            prediction = model.predict(vec)[0]
            probability = model.predict_proba(vec)[0]
            confidence = max(probability)

            # 4. Show Result
            if prediction == 'positive':
                st.success(f"### Sentiment: POSITIVE 😊")
                st.progress(confidence)
                st.write(f"Confidence: {confidence*100:.2f}%")
            else:
                st.error(f"### Sentiment: NEGATIVE 😡")
                st.progress(confidence)
                st.write(f"Confidence: {confidence*100:.2f}%")

            with st.expander("See cleaned text"):
                st.write(cleaned)