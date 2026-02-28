import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import pickle

try:
    # Load dataset
    data = pd.read_csv("news.csv")

    # Check required columns
    required_columns = ["title", "text", "label"]
    for col in required_columns:
        if col not in data.columns:
            raise Exception(f"Missing column: {col}")

    # Fill missing values
    data["title"] = data["title"].fillna("")
    data["text"] = data["text"].fillna("")

    # Combine title + text
    data["content"] = data["title"] + " " + data["text"]

    X = data["content"]
    y = data["label"]

    # Convert text into numbers
    vectorizer = TfidfVectorizer(stop_words="english")
    X_vector = vectorizer.fit_transform(X)

    # Train model (increase max_iter to avoid convergence error)
    model = LogisticRegression(max_iter=1000)
    model.fit(X_vector, y)

    # Save model
    with open("model.pkl", "wb") as f:
        pickle.dump(model, f)

    with open("vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)

    print("Model trained successfully!")

except Exception as e:
    print("Error occurred:", e)