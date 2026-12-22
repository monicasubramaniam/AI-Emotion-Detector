# AI Emotion Detector

## Project Overview
An NLP-based Machine Learning project that predicts emotions from user-input text.

## Technologies Used
- Python
- Scikit-learn
- TF-IDF Vectorization
- Logistic Regression

## Emotions Detected
- Happy
- Sad
- Angry
- Fear
- Surprise

## How It Works
1. Collects sample sentences with emotion labels.
2. Converts text into numerical features using TF-IDF.
3. Trains a Logistic Regression classification model.
4. Accepts a new sentence from the user.
5. Predicts the emotion based on the trained model.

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

Run:

`python emotion_detection.py`

## Future Improvements
- Increase the training dataset.
- Improve prediction accuracy.
- Add more emotion categories.
- Build a simple web interface.

**Note:** This is a beginner-level educational project. Predictions may not always be accurate because the training dataset is small.
