import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.title("🫁 Pneumonia Detection")
st.write("Upload a chest X-ray image for analysis")

# Load model
@st.cache_resource
def load_model():
    try:
        return tf.keras.models.load_model('best_pneumonia_model.h5')
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None

model = load_model()

if model is None:
    st.stop()

uploaded_file = st.file_uploader("Choose an X-ray image...", type=['png', 'jpg', 'jpeg'])

if uploaded_file is not None:
    # Display image
    image = Image.open(uploaded_file).convert('L')
    st.image(image, caption="Uploaded X-ray", use_column_width=True)

    if st.button("Analyze Image"):
        # Preprocess
        img_resized = image.resize((150, 150))
        img_array = np.array(img_resized) / 255.0
        img_array = np.expand_dims(img_array, axis=[0, -1])

        # Predict
        prediction = model.predict(img_array)[0][0]

        # Results
        if prediction > 0.5:
            st.error(f"⚠️ PNEUMONIA DETECTED (Confidence: {prediction*100:.1f}%)")
        else:
            st.success(f"✅ NORMAL (Confidence: {(1-prediction)*100:.1f}%)")

        st.progress(float(prediction))
        st.warning("⚠️ This is for educational purposes only. Consult a doctor for medical advice.")