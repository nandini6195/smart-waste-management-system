import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np

# Constants
IMG_SIZE = 128
CLASS_NAMES = ['hazardous', 'organic', 'plastic', 'recyclable']  # adjust if needed

# Load the trained model
model = tf.keras.models.load_model('waste_classification_model.h5')

# Title
st.title("Waste Classification App")
st.write("Upload a waste image, and the model will classify it into one of the categories.")

# Upload image
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display uploaded image
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image', use_column_width=True)

    # Preprocess the image
    img = image.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img) / 255.0  # normalize
    if img_array.shape[-1] == 4:  # Handle images with alpha channel
        img_array = img_array[:, :, :3]
    img_array = np.expand_dims(img_array, axis=0)  # add batch dimension

    # Predict
    predictions = model.predict(img_array)
    predicted_class = CLASS_NAMES[np.argmax(predictions)]

    # Show results
    st.success(f"Prediction: **{predicted_class.capitalize()}**")
    st.bar_chart(predictions[0])
