import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import httpx
import os

# --- CONFIG ---
st.set_page_config(
    page_title="Cancer Type Classifier",
    page_icon="🧬",
    layout="centered"
)

# --- LOAD MODEL ---
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model('models/heart_disease_classifier.h5')
    return model

model = load_model()

# --- CLASS NAMES ---
CLASS_NAMES = ["Clear Cells", "Endometriosis", "Mucinous", "Non-cancerous", "Serous"]

# --- PREDICTION FUNCTION ---
def predict(image: Image.Image):
    img = image.resize((224, 224))
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    predictions = model.predict(img_array)
    predicted_index = np.argmax(predictions[0])
    confidence = float(predictions[0][predicted_index])
    return CLASS_NAMES[predicted_index], confidence

# --- OPENROUTER SETUP ---
OPENROUTER_API_KEY = st.secrets["OPENROUTER_API_KEY"]
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

# --- UI HEADER ---
st.title("🧬 Ovarian Cancer Type Detector")
st.markdown("Upload a **histopathology image** to detect the type of ovarian tumor.")

# --- FILE UPLOAD ---
uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    with st.spinner("Classifying..."):
        label, confidence = predict(image)
        st.success(f"**Prediction:** {label}")
        st.info(f"**Confidence:** {confidence*100:.2f}%")

# --- AI CHAT SYSTEM USING OPENROUTER ---

OPENROUTER_API_KEY = st.secrets["OPENROUTER_API_KEY"]
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

st.markdown("---")
st.subheader("💬 Ask the AI Medical Assistant")

if 'chat_history' not in st.session_state:
    st.session_state.chat_history = [
        {"role": "system", "content": "You are a professional medical assistant helping with ovarian cancer pathology and treatment."}
    ]

user_input = st.text_input("Ask something about ovarian cancer")

if user_input:
    st.session_state.chat_history.append({"role": "user", "content": user_input})

    with st.spinner("Getting response..."):
        try:
            json_data = {
                "model": "mistralai/mistral-7b-instruct:free",
                "messages": st.session_state.chat_history,
                "max_tokens": 512,
                "temperature": 0.7
            }
            headers = {
                "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                "Content-Type": "application/json"
            }
            response = httpx.post(OPENROUTER_URL, headers=headers, json=json_data)
            response.raise_for_status()
            data = response.json()
            reply = data["choices"][0]["message"]["content"]
            st.session_state.chat_history.append({"role": "assistant", "content": reply})
        except Exception as e:
            reply = f"⚠️ OpenRouter API error: {e}"
            st.session_state.chat_history.append({"role": "assistant", "content": reply})

for msg in st.session_state.chat_history[1:]:
    if msg["role"] == "user":
        st.markdown(f"**👤 You:** {msg['content']}")
    else:
        st.markdown(f"**🧠 Assistant:** {msg['content']}")