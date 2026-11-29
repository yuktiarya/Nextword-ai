
import streamlit as st
import pickle
import numpy as np
from pathlib import Path
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


# ------------------------------
# Streamlit Configuration
# ------------------------------
st.set_page_config(
    page_title="Next Word Prediction",
    page_icon="🧠",
    layout="centered"
)


# ------------------------------
# Project File Paths
# ------------------------------
BASE_DIR = Path(__file__).parent

MODEL_PATH = BASE_DIR / "lstm_model.h5"
TOKENIZER_PATH = BASE_DIR / "tokenizer.pkl"
MAX_LEN_PATH = BASE_DIR / "max_len.pkl"


# ------------------------------
# Load Saved Resources
# ------------------------------
@st.cache_resource
def load_resources():

    model = load_model(MODEL_PATH)

    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)

    with open(MAX_LEN_PATH, "rb") as f:
        max_len = pickle.load(f)

    return model, tokenizer, max_len


# ------------------------------
# Prediction Function
# ------------------------------
def predict_next_word(text, model, tokenizer, max_len):

    # Convert text into token IDs
    sequence = tokenizer.texts_to_sequences([text])[0]

    # If input contains no known words
    if len(sequence) == 0:
        return ""

    # Input length used during training
    input_length = max_len - 1

    # Keep only the latest tokens
    sequence = sequence[-input_length:]

    # Padding
    sequence = pad_sequences(
        [sequence],
        maxlen=input_length,
        padding="pre"
    )

    # Predict next word
    predictions = model.predict(
        sequence,
        verbose=0
    )

    # Get predicted word index
    predicted_index = int(np.argmax(predictions[0]))

    # Convert index into word
    next_word = tokenizer.index_word.get(
        predicted_index,
        ""
    )

    return next_word


# ------------------------------
# Load Model
# ------------------------------
try:

    with st.spinner("Loading LSTM model..."):

        model, tokenizer, max_len = load_resources()

    st.success("Model loaded successfully!")

except Exception as e:

    st.error("Error while loading model or saved files.")

    st.exception(e)

    st.stop()


# ------------------------------
# Streamlit UI
# ------------------------------
st.title("🧠 Next Word Prediction (LSTM)")

st.write(
    "Enter a sentence and the model will predict "
    "the next word."
)

user_input = st.text_input(
    "✍️ Enter text:",
    placeholder="Type a sentence here..."
)


# ------------------------------
# Predict Button
# ------------------------------
if st.button("Predict Next Word", type="primary"):

    if user_input.strip() == "":

        st.warning("Please enter some text.")

    else:

        next_word = predict_next_word(
            user_input,
            model,
            tokenizer,
            max_len
        )

        if next_word:

            st.success(
                f"Predicted Next Word: {next_word}"
            )

        else:

            st.warning(
                "Unable to predict the next word. "
                "Please enter words from the training vocabulary."
            )


# ------------------------------
# Footer
# ------------------------------
st.markdown("---")

st.caption(
    "LSTM-based Next Word Prediction using Streamlit"
)
