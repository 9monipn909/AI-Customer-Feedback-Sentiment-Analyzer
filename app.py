import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="AI Customer Feedback Analyzer",
    page_icon="💬",
    layout="wide"
)

st.title("AI Customer Feedback Sentiment Analyzer")

st.write(
    "Enter customer feedback below to predict "
    "whether the sentiment is Positive, Negative or Neutral."
)

MODEL_PATH = Path("sentiment_model.pkl")

if not MODEL_PATH.exists():
    st.warning(
        "Model not found. Please train the model "
        "using train_model.py before running the app."
    )
    st.stop()

model = joblib.load(MODEL_PATH)

feedback = st.text_area(
    "Enter Customer Feedback",
    placeholder="Example: The service was excellent!"
)

if st.button("Analyze Sentiment"):

    if feedback.strip():

        prediction = model.predict([feedback])[0]

        probabilities = model.predict_proba([feedback])[0]
        confidence = max(probabilities) * 100

        if prediction == "positive":
            st.success("😊 Positive Feedback")

        elif prediction == "negative":
            st.error("😞 Negative Feedback")

        else:
            st.info("😐 Neutral Feedback")

        st.metric("Prediction Confidence", f"{confidence:.2f}%")

    else:
        st.warning("Please enter customer feedback.")

st.divider()

st.subheader("Try Sample Feedback")

st.write("Positive: The product is excellent and amazing.")

st.write("Negative: The service was very poor and disappointing.")

st.write("Neutral: I received my order today.")
