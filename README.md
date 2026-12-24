# AI Emotion Detector

## Project Overview
An NLP-based Machine Learning project that predicts emotions from user-input text using TF-IDF Vectorization and Logistic Regression. The project includes an interactive web application built with Streamlit.

## Technologies Used
- Python
- Scikit-learn
- Pandas
- TF-IDF Vectorization
- Logistic Regression
- Streamlit
- Joblib

## Emotions Detected
- Happy
- Sad
- Angry
- Fear
- Surprise

## How It Works
1. Uses a labeled dataset containing 150 sample sentences.
2. Converts text into numerical features using TF-IDF.
3. Trains a Logistic Regression classification model.
4. Saves the trained model using Joblib.
5. Accepts new text through a Streamlit web interface.
6. Predicts the emotion and displays prediction confidence.

## Model Evaluation
- Test Accuracy: 50%
- 5-Fold Cross-Validation Average: 60.67%

*Note: This is a beginner-level educational project. The dataset is relatively small, so predictions may not always be accurate. Prediction confidence is not the same as model accuracy.*

## Sample Predictions

| Input | Predicted Emotion |
|---|---|
| I got my dream job | Happy |
| I miss my friends | Sad |
| I'm worried about my future | Fear |
| I cannot believe this happened | Surprise |

## How to Run

Install dependencies:

`pip install -r requirements.txt`

Run the Streamlit application:

`python -m streamlit run emotion_app.py`

## Project Files
- `emotion_detection.py` – Model training and evaluation.
- `emotion_app.py` – Streamlit web application.
- `emotion_model.pkl` – Saved trained model and TF-IDF vectorizer.

## Future Improvements
- Improve prediction accuracy.
- Explore larger and more diverse datasets.
- Add more emotion categories.
- Enhance the web application interface.
