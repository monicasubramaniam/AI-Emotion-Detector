from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

#training examples
x=[
    "I'm very happy",
    "I'm got my dream job",
    "i feel excited",
    "Today is wonderful",
    "I'm feeling joyful",

    "I feel lonely",
    "I am very sad",
    "I miss my friends",
    "I feel heartbroken",
    "Today is a bad day",

    "I am so angry",
    "I feel frustrated",
    "This is irriatating",
    "I am furious",
    "I hate this situation",

    "I am scared",
    "I feel nervous",
    "I am afraid",
    "I fear failure",
    "I am worried",

    "I am surpirised",
    "I cannot believe this",
    "I am amazed",
    "What an unexpected moment",
    "I was shocked by the news"
]

# emotion labels
y=[
    "Happy", "Happy", "Happy", "Happy", "Happy",
    "Sad", "Sad", "Sad", "Sad", "Sad",
    "Angry", "Angry", "Angry", "Angry", "Angry",
    "Fear", "Fear", "Fear", "Fear", "Fear",
    "Surprise", "Surprise", "Surprise", "Surprise", "Surprise"
]

#convert text into numerical values
vectorizer=TfidfVectorizer()
x_vectors=vectorizer.fit_transform(x)

#train the model
model=LogisticRegression()
model.fit(x_vectors, y)

#get user input
user_input= input("enter your sentence:")

#convert input into numbers
input_vector=vectorizer.transform([user_input])

#predict emotion
prediction=model.predict(input_vector)
print("predicted emotion:", prediction[0])
