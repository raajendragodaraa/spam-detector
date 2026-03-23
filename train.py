import pandas as pd
import urllib.request
import os
import pickle
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

def main():
    dataset_url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
    dataset_path = "sms.tsv"
    
    # Download dataset if it doesn't exist
    if not os.path.exists(dataset_path):
        print("Downloading dataset...")
        urllib.request.urlretrieve(dataset_url, dataset_path)
        print("Download complete.")
        
    print("Loading dataset...")
    df = pd.read_csv(dataset_path, sep='\t', names=["label", "message"])
    
    print("Vectorizing text...")
    vectorizer = CountVectorizer()
    X = vectorizer.fit_transform(df["message"])
    
    print("Mapping labels...")
    y = df["label"].map({"ham": 0, "spam": 1})
    
    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Training Naive Bayes model...")
    model = MultinomialNB()
    model.fit(X_train, y_train)
    
    accuracy = model.score(X_test, y_test)
    print(f"Model Accuracy: {accuracy:.4f}")
    
    print("Saving model and vectorizer...")
    with open("model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open("vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)
        
    print("Setup complete! You can now run the Flask app.")

if __name__ == "__main__":
    main()
