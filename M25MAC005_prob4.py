"""
Sports vs Politics Classification (Alternative Algorithms)

Features:
- Count
- TF-IDF
- TF-IDF + Bigrams
- Normalized Frequency Embedding

Models:
- SGD Classifier
- Random Forest
- KNN

Usage:
python M25MAC005_prob4.py sports.txt politics.txt
"""

import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score



# Data Loader

def read_dataset(file1, file2):
    texts, labels = [], []

    for line in open(file1, encoding="utf-8"):
        if line.strip():
            texts.append(line.strip())
            labels.append("sports")

    for line in open(file2, encoding="utf-8"):
        if line.strip():
            texts.append(line.strip())
            labels.append("politics")

    return texts, labels



# Feature Functions

def get_feature_sets():
    return {
        "Count": CountVectorizer(),
        "TFIDF": TfidfVectorizer(),
        "Bigram_TFIDF": TfidfVectorizer(ngram_range=(1, 2))
    }


def normalized_freq(train_texts, test_texts):
    vec = CountVectorizer()
    X_train = vec.fit_transform(train_texts).toarray()
    X_test = vec.transform(test_texts).toarray()

    X_train = X_train / (X_train.sum(axis=1, keepdims=True) + 1e-9)
    X_test = X_test / (X_test.sum(axis=1, keepdims=True) + 1e-9)

    return X_train, X_test


# ML Algorithms

def get_models():
    return {
        "SGD": SGDClassifier(loss="hinge", max_iter=1000),
        "RandomForest": RandomForestClassifier(n_estimators=100),
        "KNN": KNeighborsClassifier(n_neighbors=5)
    }


# Evaluation Function

def evaluate(clf, Xtr, Xte, ytr, yte):
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)

    return (
        accuracy_score(yte, pred),
        precision_score(yte, pred, average="weighted"),
        recall_score(yte, pred, average="weighted"),
        f1_score(yte, pred, average="weighted")
    )



# Main Functions

def main(file1, file2):

    texts, labels = read_dataset(file1, file2)

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=11
    )

    features = get_feature_sets()
    models = get_models()

    records = []

    # Standard features
    for feat_name, vectorizer in features.items():

        Xtr = vectorizer.fit_transform(X_train)
        Xte = vectorizer.transform(X_test)

        for model_name, clf in models.items():
            acc, prec, rec, f1 = evaluate(clf, Xtr, Xte, y_train, y_test)

            records.append([feat_name, model_name, acc, prec, rec, f1])

    # Normalized embedding feature
    Xtr, Xte = normalized_freq(X_train, X_test)

    for model_name, clf in models.items():
        acc, prec, rec, f1 = evaluate(clf, Xtr, Xte, y_train, y_test)
        records.append(["NormFreq", model_name, acc, prec, rec, f1])

  
    # Creating Comparison Table
   
    df = pd.DataFrame(records,
                      columns=["Feature", "Model",
                               "Accuracy", "Precision", "Recall", "F1"])

    print("\n=== Model Comparison ===\n")
    print(df.to_string(index=False, float_format="%.3f"))

    df.to_csv("results_table.csv", index=False)

    # Plot accuracy comparison
    pivot = df.pivot(index="Feature", columns="Model", values="Accuracy")
    plt.figure(figsize=(8,5))
    for model in pivot.columns:
        plt.plot(pivot.index, pivot[model], marker='o', label=model)

    plt.title("Accuracy Trend Across Features")
    plt.xlabel("Feature")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig("accuracy_line.png", dpi=300)
    plt.show()

        
    # Selecting Best Model Based on Accuracy
  
    best_row = df.loc[df["Accuracy"].idxmax()]
    best_feature = best_row["Feature"]
    best_model_name = best_row["Model"]

    print("\nBest Model Selected:")
    print(f"Feature: {best_feature}, Model: {best_model_name}")

    # Get the best model object again
    models = get_models()
    best_model = models[best_model_name]

    # Prepare full training data using best feature
    if best_feature == "NormFreq":
        X_full_train, _ = normalized_freq(texts, texts)
        best_model.fit(X_full_train, labels)

        def transform_input(sentence):
            vec = CountVectorizer()
            vec.fit(texts)
            arr = vec.transform([sentence]).toarray()
            arr = arr / (arr.sum(axis=1, keepdims=True) + 1e-9)
            return arr

    else:
        vectorizers = get_feature_sets()
        vectorizer = vectorizers[best_feature]
        X_full_train = vectorizer.fit_transform(texts)
        best_model.fit(X_full_train, labels)

        def transform_input(sentence):
            return vectorizer.transform([sentence])

   
    # User Input Prediction
   
    print("\nEnter a sentence to classify (type 'exit' to stop):")

    while True:
        user_text = input(">> ")

        if user_text.lower() == "exit":
            break

        X_input = transform_input(user_text)
        prediction = best_model.predict(X_input)[0]

        print(f"Predicted Category: {prediction}")



if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python M25MAC005_prob4.py sports.txt politics.txt")
        sys.exit()

    main(sys.argv[1], sys.argv[2])
