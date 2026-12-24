from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.pipeline import make_pipeline
import pandas as pd
import joblib

#training examples
x=[
    "I'm very happy",
    "I got my dream job",
    "i feel excited",
    "Today is wonderful",
    "I'm feeling joyful",
    "Today I am feeling amazing",
    "I am so cheerful",
    "This makes me smile",
    "I am extremely delighted",
    "I feel wonderful today",
    "I am having a great day",
    "Everything feels positive",
    "I am thrilled about my success",
    "I am glad everything worked out",
    "I feel full of joy",
    "I am celebrating my achievement",
    "This is the best day ever",
    "I am pleased with the results",
    "I feel blessed and grateful",
    "I cannot stop smiling",
    "I am excited about my future",
    "I feel fantastic",
    "I am enjoying every moment",
    "I am happy with my progress",
    "My heart is filled with joy",
    "I received wonderful news",
    "I feel optimistic today",
    "I am satisfied with my life",
    "This experience made me happy",
    "I am truly content",

    "I feel lonely",
    "I am very sad",
    "I miss my friends",
    "I feel heartbroken",
    "Today is a bad day",
    "I feel empty inside",
    "Nothing seems to make me happy",
    "I am disappointed with myself",
    "I feel left out",
    "I am having a difficult day",
    "I feel like crying",
    "I am missing someone special",
    "My heart feels heavy",
    "I feel hopeless today",
    "I am unhappy with the situation",
    "I feel emotionally exhausted",
    "I wish things were different",
    "I am feeling down",
    "I feel abandoned",
    "I am struggling with sadness",
    "Everything feels difficult today",
    "I feel disconnected from everyone",
    "I am upset about what happened",
    "I cannot stop thinking about my loss",
    "I feel miserable",
    "I am not feeling okay",
    "I feel disappointed by the outcome",
    "I am going through a tough time",
    "I feel alone even in a crowd",
    "I am deeply hurt",

    "I am so angry",
    "I feel frustrated",
    "This is irritating",
    "I am furious",
    "I hate this situation",
    "I am extremely annoyed",
    "This makes me so mad",
    "I am losing my patience",
    "I am furious about this",
    "I cannot tolerate this behavior",
    "I feel irritated right now",
    "This situation makes me angry",
    "I am fed up with everything",
    "I am upset with their behavior",
    "I feel rage building inside me",
    "I am frustrated with this problem",
    "I cannot control my anger",
    "I am annoyed by this decision",
    "This is completely unacceptable",
    "I am angry about the outcome",
    "I feel disrespected",
    "I am sick of these problems",
    "That comment made me furious",
    "I am extremely irritated",
    "I hate being treated this way",
    "I am angry with myself",
    "This is driving me crazy",
    "I feel offended by those words",
    "I am very annoyed today",
    "I cannot stand this anymore",

    "I am scared",
    "I feel nervous",
    "I am afraid",
    "I fear failure",
    "I am worried",
    "I am terrified of what might happen",
    "I feel unsafe",
    "I am afraid of being alone",
    "I am worried about the future",
    "I feel anxious about tomorrow",
    "I am frightened by the situation",
    "I fear something bad will happen",
    "I am scared to make a mistake",
    "I feel uneasy about this",
    "I am afraid of losing someone",
    "I am panicking right now",
    "I feel threatened",
    "I am nervous about the results",
    "I am scared of failure",
    "I feel uncertain and afraid",
    "I am frightened by the darkness",
    "I worry about my safety",
    "I am afraid to take risks",
    "I feel anxious and restless",
    "I am scared of the unknown",
    "I am trembling with fear",
    "I feel extremely nervous",
    "I am afraid of what people might think",
    "I fear being rejected",
    "I am worried something will go wrong",

    "I am surprised",
    "I cannot believe this",
    "I am amazed",
    "What an unexpected moment",
    "I was shocked by the news",
    "I never expected this to happen",
    "What a shocking discovery",
    "I am completely astonished",
    "This is unbelievable",
    "I did not see that coming",
    "What a pleasant surprise",
    "I am stunned by the news",
    "I cannot believe my eyes",
    "This caught me off guard",
    "I am amazed by this result",
    "What an incredible moment",
    "I was not expecting this",
    "This is beyond my imagination",
    "I am shocked by the announcement",
    "What a surprising experience",
    "I never imagined this would happen",
    "I am speechless",
    "This news left me astonished",
    "I did not expect such a result",
    "What an unexpected gift",
    "I am surprised by your decision",
    "This is truly astonishing",
    "I was completely caught by surprise",
    "I cannot believe what just happened",
    "That was totally unexpected"
]

# emotion labels
y=[
    "Happy", "Happy", "Happy", "Happy", "Happy","Happy", "Happy", "Happy", "Happy", "Happy","Happy", "Happy", "Happy", "Happy", "Happy","Happy", "Happy", "Happy", "Happy", "Happy","Happy", "Happy", "Happy", "Happy", "Happy","Happy", "Happy", "Happy", "Happy", "Happy",
    "Sad", "Sad", "Sad", "Sad", "Sad","Sad", "Sad", "Sad", "Sad", "Sad","Sad", "Sad", "Sad", "Sad", "Sad","Sad", "Sad", "Sad", "Sad", "Sad","Sad", "Sad", "Sad", "Sad", "Sad","Sad", "Sad", "Sad", "Sad", "Sad",
    "Angry", "Angry", "Angry", "Angry", "Angry","Angry", "Angry", "Angry", "Angry", "Angry","Angry", "Angry", "Angry", "Angry", "Angry","Angry", "Angry", "Angry", "Angry", "Angry","Angry", "Angry", "Angry", "Angry", "Angry","Angry", "Angry", "Angry", "Angry", "Angry",
    "Fear", "Fear", "Fear", "Fear", "Fear","Fear", "Fear", "Fear", "Fear", "Fear","Fear", "Fear", "Fear", "Fear", "Fear","Fear", "Fear", "Fear", "Fear", "Fear","Fear", "Fear", "Fear", "Fear", "Fear","Fear", "Fear", "Fear", "Fear", "Fear",
    "Surprise", "Surprise", "Surprise", "Surprise", "Surprise","Surprise", "Surprise", "Surprise", "Surprise", "Surprise","Surprise", "Surprise", "Surprise", "Surprise", "Surprise","Surprise", "Surprise", "Surprise", "Surprise", "Surprise","Surprise", "Surprise", "Surprise", "Surprise", "Surprise","Surprise", "Surprise", "Surprise", "Surprise", "Surprise",
]

pipeline = make_pipeline(
    TfidfVectorizer(
        ngram_range=(1, 3),
        max_features=2000,
        stop_words="english",
        sublinear_tf=True
    ),
    LogisticRegression(
        alpha=0.001,
        max_iter=1000
    )
)


# 3. Perform 5-fold cross-validation
scores = cross_val_score(
    pipeline,
    x,
    y,
    cv=5,
    scoring="accuracy"
)


# 4. Display results
print("Fold accuracies:", scores)
print("Average accuracy:", scores.mean())
print("Average accuracy (%):", scores.mean() * 100)
x_train, x_test, y_train, y_test=train_test_split(
    x,y,
    test_size=0.2,
    random_state=42,
    stratify=y
    )

df = pd.DataFrame({
    "text": x,
    "emotion": y
})

print("Total rows:", len(df))
print("Duplicate sentences:", df["text"].duplicated().sum())
print("\nEmotion distribution:")
print(df["emotion"].value_counts())

#convert text into numerical values
vectorizer=TfidfVectorizer(
    ngram_range=(1,3),
    max_features=2000,
    stop_words="english",
    sublinear_tf=True
    )

x_train_vectors=vectorizer.fit_transform(x_train)
x_test_vectors=vectorizer.transform(x_test)

#train the model
for alpha in [0.001, 0.01, 0.1, 1, 10]:
    model=LogisticRegression(
    alpha=alpha,
    max_iter=1000,
    class_weight='balanced'
    )
    model.fit(x_train_vectors, y_train)
    y_pred=model.predict(x_test_vectors)
    print("Alpha:", alpha)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("--------------------")
    print(classification_report(y_test, y_pred))
    results = pd.DataFrame({
        "Actual": y_test,
        "Predicted": y_pred
        })
    print(results[results["Actual"] != results["Predicted"]])
    

# Train final model with best Alpha
model = LogisticRegression(
    alpha=0.001,
    max_iter=1000,
    class_weight='balanced'
)
model.fit(x_train_vectors, y_train)
feature_names = vectorizer.get_feature_names_out()

happy_index = list(model.classes_).index("Happy")

happy_weights = model.coef_[happy_index]

top_happy_words = happy_weights.argsort()[-15:][::-1]

for index in top_happy_words:
    print(feature_names[index], happy_weights[index])

y_pred = model.predict(x_test_vectors)

# Check Happy predictions
for sentence, actual, predicted in zip(x_test, y_test, y_pred):
    if actual == "Happy":
        print("Sentence:", sentence)
        print("Actual:", actual)
        print("Predicted:", predicted)
        print("----------------")
#check vocabulary
print("Learned vocabulary:")
print(vectorizer.get_feature_names_out())

#get user input
user_input= input("enter your sentence:")

#convert input into numbers
input_vector=vectorizer.transform([user_input])

#predict emotion
prediction=model.predict(input_vector)
print("predicted emotion:", prediction[0])

accuracy=accuracy_score(y_test,y_pred)
print("Model Accuracy:", accuracy)

cm=confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(cm)

# Train final model using all 150 sentences
final_vectorizer = TfidfVectorizer(
    ngram_range=(1, 3),
    max_features=2000,
    stop_words="english",
    sublinear_tf=True
)

final_vectors = final_vectorizer.fit_transform(x)

final_model = LogisticRegression(
    alpha=0.001,
    max_iter=1000,
    class_weight='balanced'
)

final_model.fit(final_vectors, y)

joblib.dump(
    (final_vectorizer, final_model),
    "emotion_model.pkl"
)

print("Model saved successfully!")
