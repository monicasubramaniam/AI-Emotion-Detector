import streamlit as st
import joblib

# Load trained model
vectorizer, model = joblib.load("emotion_model.pkl")

st.title("AI Emotion Detection")
st.write("Enter a sentence to identify its emotion.")

user_input = st.text_input("Enter your sentence:")

if st.button("Predict Emotion"):
    if user_input.strip():
        input_vector = vectorizer.transform([user_input])
        prediction = model.predict(input_vector)
        probabilities = model.predict_proba(input_vector)
        confidence = max(probabilities[0]) * 100

        st.success(f"Predicted Emotion: {prediction[0]}")
        st.info(f"Confidence: {confidence:.2f}%")
    else:
        st.warning("Please enter a sentence.")
