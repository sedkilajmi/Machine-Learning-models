# 👕 Fashion MNIST Classifier

A Streamlit web application that classifies fashion items in images using a pre-trained **Convolutional Neural Network (CNN)** trained on the Fashion MNIST dataset.

---

## Features

- Upload an image of a clothing item (RGB format: PNG, JPG, JPEG).
- Automatically preprocesses the image (grayscale conversion and resizing to 28x28).
- Predicts the clothing category using a trained CNN model.
- Displays the predicted class along with probabilities in a bar chart.

---

## Fashion MNIST Classes

The model can classify the following categories:

- T-shirt/top
- Trouser
- Pullover
- Dress
- Coat
- Sandal
- Shirt
- Sneaker
- Bag
- Ankle boot

---

## Installation

1. Clone this repository:

```bash
git clone https://github.com/sedkilajmi Machine-Learning-models.git
cd fashion-mnist-classifier
python -m venv venv
source venv/bin/activate  # macOS/Linux
venv\Scripts\activate     # Windows
pip install -r requirements.txt
Usage

Run the Streamlit app:

streamlit run app.py


Open the link in your browser (usually http://localhost:8501).

Upload an image of a clothing item.

See the predicted class and the probability distribution for all classes.
How It Works

Users upload an image in RGB format.

The app converts it to grayscale and resizes it to 28x28 pixels.

The image is normalized and reshaped into a 4D array for CNN input.

The pre-trained CNN predicts the probabilities for each Fashion MNIST category.

The app displays the predicted class and a bar chart of probabilities.
Requirements

Python 3.8+

Streamlit

TensorFlow / Keras

NumPy

Pillow (PIL)

Matplotlib

Install dependencies via:

pip install streamlit tensorflow numpy pillow matplotlib
```
