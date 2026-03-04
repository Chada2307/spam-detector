import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
import joblib
import urllib.request
import zipfile
import os

def setup_data():
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
    zip_path = "sms_data.zip"

    if not os.path.exists("SMSSpamCollection"):
        print("pobieranie danych")
        urllib.request.urlretrieve(url, zip_path)
        with zipfile.ZipFile(zip_path, 'r') as zip_file:
            zip_file.extractall(".")

    df = pd.read_csv("SMSSpamCollection", sep='\t', names= ['label','message'])
    df['label'] = df['label'].map({'ham': 0, 'spam': 1})
    return df

def train():
    print("training...")
    df = setup_data()

    X_train, X_test, y_train, y_test = train_test_split(df['message'], df['label'], test_size=0.2, random_state=42)

    vectorizer = CountVectorizer()
    X_train_vec = vectorizer.fit_transform(X_train)

    model = MultinomialNB()
    model.fit(X_train_vec, y_train)

    X_test_vec = vectorizer.transform(X_test)
    preds = model.predict(X_test_vec)
    acc = accuracy_score(y_test, preds)
    print(f"model trained. accuracy: {acc:.2f}")

    joblib.dump(model, 'model.joblib')
    joblib.dump(vectorizer, 'vectorizer.joblib')

    print("model and vector files saved")

if __name__ == "__main__":
    train()

