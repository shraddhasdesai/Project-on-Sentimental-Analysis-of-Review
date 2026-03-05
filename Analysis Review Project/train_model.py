import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# Updated dataset with 3 sentiments
data = {
    "review": [
        "This product is amazing",
        "Worst experience ever",
        "I love this movie",
        "Very bad quality",
        "It is okay, nothing special",
        "Average performance",
        "Absolutely fantastic",
        "Not good at all",
        "The movie was fine",
        "It works as expected"
    ],
    "sentiment": [
        "Positive",
        "Negative",
        "Positive",
        "Negative",
        "Neutral",
        "Neutral",
        "Positive",
        "Negative",
        "Neutral",
        "Neutral"
    ]
}

df = pd.DataFrame(data)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    df["review"], df["sentiment"], test_size=0.2
)

# TF-IDF Vectorization
vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    stop_words='english'
)
X_train_vec = vectorizer.fit_transform(X_train)

# Logistic Regression Model
model = LogisticRegression()
model.fit(X_train_vec, y_train)

# Save model
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("Model trained successfully with 3 classes!")