import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

DATA_PATH = os.path.join("data", "emails.csv")
MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "spam_model.pkl")

def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError("data/emails.csv was not found.")

    data = pd.read_csv(DATA_PATH)
    required_columns = {"text", "label"}
    if not required_columns.issubset(data.columns):
        raise ValueError("CSV must contain these columns: text, label")

    data = data.dropna(subset=["text", "label"])
    data["text"] = data["text"].astype(str).str.strip()
    data = data[data["text"] != ""]
    data["label"] = data["label"].map({"ham": 0, "spam": 1})

    if data["label"].isna().any():
        raise ValueError("Labels must be ham or spam.")
    if data["label"].nunique() < 2:
        raise ValueError("The dataset must contain both ham and spam emails.")

    X_train, X_test, y_train, y_test = train_test_split(
        data["text"],
        data["label"],
        test_size=0.25,
        random_state=42,
        stratify=data["label"]
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=5000
        )),
        ("classifier", MultinomialNB())
    ])

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print("\\nModel test results")
    print("------------------")
    print("Accuracy:", round(accuracy_score(y_test, predictions) * 100, 2), "%")
    print("\\nReport:")
    print(classification_report(
        y_test, predictions,
        labels=[0, 1],
        target_names=["Genuine", "Spam"],
        zero_division=0
    ))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions, labels=[0, 1]))

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print("\\nModel saved to:", MODEL_PATH)

if __name__ == "__main__":
    main()
