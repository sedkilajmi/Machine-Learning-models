# 📚 Book Popularity Predictor

A Streamlit web application that predicts the popularity of a book based on its details, reviews, and description using a trained machine learning model (Random Forest).

---

## Features

- Enter book details: **title**, **authors**, **category**, **reviews**, **summary**, and **description**.  
- Predict whether the book will be popular using a **Random Forest Classifier**.  
- Automatically processes review helpfulness and text features using **CountVectorizer**.  
- Displays the predicted popularity instantly.

---

## Screenshots

![Screenshot of the app](screenshots/app_screenshot.png)  
*Replace with your actual screenshot path.*

---

## Installation

1. Clone this repository:

```bash
git clone https://github.com/sedkilajmi Machine-Learning-models.git
cd book-popularity-predictor

    Create a virtual environment and activate it:

python -m venv venv
source venv/bin/activate  # macOS/Linux
venv\Scripts\activate     # Windows

    Install the required packages:

pip install -r requirements.txt

    Note: Make sure book_popularityNew.pkl and vectorizerNew.pkl are in the project folder.

Usage

Run the Streamlit app:

streamlit run app.py

    Open the link shown in your terminal (usually http://localhost:8501).

    Fill in the book details in the form.

    Click Predict Popularity to see the result.

How It Works

    The app takes user input for book attributes.

    It processes the review helpfulness (e.g., 5/10 → percentage of helpful reviews).

    Text features from review text, summary, and description are converted into numeric features using a CountVectorizer.

    Categories are one-hot encoded to match the training features.

    The trained Random Forest Classifier predicts the popularity and displays it.

Requirements

    Python 3.8+

    Streamlit

    Pandas

    NumPy

    scikit-learn

    joblib

Install dependencies via:

pip install streamlit pandas numpy scikit-learn joblib