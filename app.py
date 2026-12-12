
import streamlit as st
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    pipeline
)

st.set_page_config(
    page_title="Sarcasm & Sentiment Analyzer",
    page_icon="🔍",
    layout="centered"
)

# Load both models
@st.cache_resource
def load_models():

    model_id = "arnavsalunkhe01/sarcasm-bert-weighted"

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    sarcasm_model = AutoModelForSequenceClassification.from_pretrained(
        model_id
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    sarcasm_model.to(device)
    sarcasm_model.eval()

    sentiment_model = pipeline(
        "sentiment-analysis",
        model="cardiffnlp/twitter-roberta-base-sentiment-latest",
        device=-1
    )

    return tokenizer, sarcasm_model, sentiment_model, device


tokenizer, sarcasm_model, sentiment_model, device = load_models()


# Analyze text
def analyze_text(text):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    ).to(device)

    with torch.no_grad():
        outputs = sarcasm_model(**inputs)

    probabilities = torch.softmax(outputs.logits, dim=1)[0]

    prediction = torch.argmax(probabilities).item()

    labels = ["Non-sarcastic", "Sarcastic"]

    sentiment = sentiment_model(text)[0]

    return {
        "Sarcasm": labels[prediction],
        "Sarcasm Confidence": f"{probabilities[prediction].item() * 100:.2f}%",
        "Base Sentiment": sentiment["label"],
        "Sentiment Confidence": f"{sentiment['score'] * 100:.2f}%"
    }


# User interface
st.title("🔍 Sarcasm & Sentiment Analyzer")

st.write(
    "Analyze text using transformer-based deep learning models."
)

text_input = st.text_area(
    "Enter your text:",
    placeholder="Amazing! Another three hours waiting for my train.",
    height=120
)

if st.button("Analyze Text", type="primary"):

    if not text_input.strip():

        st.warning("Please enter some text first.")

    else:

        with st.spinner("Analyzing your text..."):
            result = analyze_text(text_input)

        st.subheader("Analysis Results")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Sarcasm", result["Sarcasm"])
            st.metric(
                "Sarcasm Confidence",
                result["Sarcasm Confidence"]
            )

        with col2:
            st.metric(
                "Base Sentiment",
                result["Base Sentiment"].capitalize()
            )
            st.metric(
                "Sentiment Confidence",
                result["Sentiment Confidence"]
            )

        if result["Sarcasm"] == "Sarcastic":
            st.info(
                "Possible sarcasm detected. "
                "Literal sentiment may differ from intended meaning."
            )

        st.caption(
            "Confidence scores are not guarantees of prediction correctness."
        )

st.divider()

st.caption(
    "Powered by fine-tuned BERT and CardiffNLP Twitter-RoBERTa."
)
