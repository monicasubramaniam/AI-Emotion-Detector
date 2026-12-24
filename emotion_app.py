import streamlit as st
import joblib

st.set_page_config(
    page_title="AI Emotion Detector",
    page_icon="🧠",
    layout="centered"
)

# Load trained model
vectorizer, model = joblib.load("emotion_model.pkl")
def clear_text():
    st.session_state.emotion_input = ""



st.title("🧠 AI Emotion Detector")
st.caption("Understand emotions through Natural Language Processing")
st.write("Enter a sentence to identify its emotion.")

user_input = st.text_area(
    "Enter your sentence:",
    placeholder="Example: I'm excited about my new job!",
    height=120,
    key="emotion_input"
)

if st.button("✨ Analyze Emotion", use_container_width=True):
    if user_input.strip():
        input_vector = vectorizer.transform([user_input])
        prediction = model.predict(input_vector)
        probabilities = model.predict_proba(input_vector)
        confidence = max(probabilities[0]) * 100

        st.subheader("Prediction Result")
        st.success(f"🎯 Detected Emotion: {prediction[0]}")
        st.metric("Prediction Confidence", f"{confidence:.2f}%")
        st.progress(confidence / 100)
    else:
        st.warning("Please enter a sentence.")
st.button("🔄 Clear", on_click=clear_text)
