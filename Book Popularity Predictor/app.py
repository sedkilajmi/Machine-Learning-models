import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.ensemble import RandomForestClassifier
import joblib

clf = joblib.load("book_popularityNew.pkl")  
vectorizer = joblib.load("vectorizerNew.pkl")  

st.title("Book Popularity Predictor")
st.write("Enter book details below to predict its popularity:")

title = st.text_input("Book Title")
authors = st.text_input("Authors")
categories = st.selectbox("Category", clf.feature_names_in_) 
review_helpfulness = st.text_input("Review Helpfulness (helpful/total, e.g., 5/10)")
review_text = st.text_area("Review Text")
review_summary = st.text_input("Review Summary")
description = st.text_area("Description")

if st.button("Predict Popularity"):
    new_book = pd.DataFrame([{
        "title": title,
        "authors": authors,
        "categories": categories,
        "review/helpfulness": review_helpfulness,
        "review/text": review_text.lower(),
        "review/summary": review_summary.lower(),
        "description": description.lower()
    }])
    if "review/helpfulness" in new_book.columns:
        try:
            new_book["num_reviews"] = new_book["review/helpfulness"].str.split("/", expand=True)[1].astype(int)
            new_book["num_helpful"] = new_book["review/helpfulness"].str.split("/", expand=True)[0].astype(int)
        except:
            new_book["num_reviews"] = 1
            new_book["num_helpful"] = 0
        new_book["perc_helpful_reviews"] = new_book["num_helpful"] / new_book["num_reviews"]
        new_book["perc_helpful_reviews"] = new_book["perc_helpful_reviews"].fillna(0)
        new_book.drop(columns=["review/helpfulness"], inplace=True)
    for col in ["review/text", "review/summary", "description"]:
        transformed = vectorizer.transform(new_book[col].fillna(''))
        col_name = col.split('/')[-1]
        new_book[f"positive_words_{col_name}"] = np.array(transformed.sum(axis=1)).ravel()
    new_book.drop(columns=["review/text", "review/summary", "description"], inplace=True)

    # One-hot encode category (match training features)
    for feature in clf.feature_names_in_:
        if feature not in new_book.columns:
            new_book[feature] = 0
    if categories in new_book.columns:
        new_book[categories] = 1
    X_new = new_book[clf.feature_names_in_]
    prediction = clf.predict(X_new)
    st.success(f"Predicted Popularity: {prediction[0]}")
