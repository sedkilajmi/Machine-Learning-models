# app.py
import streamlit as st
from tensorflow.keras.models import load_model
import numpy as np
from PIL import Image, ImageOps
import matplotlib.pyplot as plt

# Load the trained model
model = load_model("fashion_mnist_model.h5")

# Fashion MNIST class names
class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

st.title("👕 Fashion MNIST Classifier")

# Upload an image
uploaded_file = st.file_uploader("Upload an RGB image", type=['png','jpg','jpeg'])

if uploaded_file:
    img = Image.open(uploaded_file)
    img = ImageOps.grayscale(img)  # Convert to grayscale
    img = img.resize((28,28))      # Resize to 28x28

    img_array = np.array(img) / 255.0
    img_array = img_array.reshape((1,28,28,1))  # 4D input for CNN

    # Predict
    prediction = model.predict(img_array)
    predicted_class = np.argmax(prediction)
    probabilities = prediction[0]

    # Display uploaded image
    st.image(img, caption="Uploaded Image", use_column_width=True)

    # Show prediction
    st.write(f"Predicted Class: **{class_names[predicted_class]}**")

    # Show probabilities as a bar chart
    plt.figure(figsize=(8,4))
    plt.bar(class_names, probabilities)
    plt.xticks(rotation=45)
    plt.ylabel("Probability")
    st.pyplot(plt)
