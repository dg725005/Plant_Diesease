import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet50 import preprocess_input
import numpy as np
from PIL import Image

# 1. Page Configuration
st.set_page_config(page_title="Leaf Disease Detector", page_icon="🍃")

# 2. Loading trained model
@st.cache_resource
def load_my_model():
    return tf.keras.models.load_model('resnet_model.keras')

model = load_my_model()

# 3. Defining class names
class_names = ['Potato___Early_blight',
 'Tomato___Early_blight',
 'Squash___Powdery_mildew',
 'Grape___healthy',
 'Tomato___Tomato_mosaic_virus',
 'Potato___Late_blight',
 'Cherry___Powdery_mildew',
 'Pepper,_bell___Bacterial_spot',
 'Tomato___Septoria_leaf_spot',
 'Orange___Haunglongbing_(Citrus_greening)',
 'Tomato___Leaf_Mold',
 'Strawberry___healthy',
 'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
 'Tomato___Late_blight',
 'Potato___healthy',
 'Pepper,_bell___healthy',
 'Strawberry___Leaf_scorch',
 'Peach___Bacterial_spot',
 'Tomato___Bacterial_spot',
 'Grape___Esca_(Black_Measles)',
 'Tomato___healthy',
 'Corn___Common_rust',
 'Soybean___healthy',
 'Apple___healthy',
 'Apple___Apple_scab',
 'Corn___healthy',
 'Apple___Cedar_apple_rust',
 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)',
 'Corn___Northern_Leaf_Blight',
 'Raspberry___healthy',
 'Blueberry___healthy',
 'Peach___healthy',
 'Tomato___Target_Spot',
 'Grape___Black_rot',
 'Cherry___healthy',
 'Apple___Black_rot',
 'Corn___Cercospora_leaf_spot Gray_leaf_spot',
 'Tomato___Spider_mites Two-spotted_spider_mite'] 

# 4. Interface
st.title("Leaf Disease Classifier")
st.write("Upload an image of a leaf, and our ResNet model will identify the disease.")

uploaded_file = st.file_uploader("Choose a leaf image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display the uploaded image
    img = Image.open(uploaded_file)
    st.image(img, caption='Uploaded Leaf', use_container_width=True)
    
    st.write("Analyzing...")

    # 5. Preprocessing (Same as your training pipeline)
    img_resized = img.resize((224, 224))
    img_array = image.img_to_array(img_resized)
    img_batch = np.expand_dims(img_array, axis=0)
    img_preprocessed = preprocess_input(img_batch)

    # 6. Prediction
    predictions = model.predict(img_preprocessed)
    score = tf.nn.softmax(predictions[0]) # Use softmax if not already in model output
    
    predicted_class = class_names[np.argmax(score)]
    confidence = 100 * np.max(score)

    # 7. Output Result
    st.success(f"Result: **{predicted_class}**")
    st.info(f"Confidence Level: {confidence:.2f}%")