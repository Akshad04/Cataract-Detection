import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(page_title="Cataract Detection", layout="centered")

# Load the cataract model
model_path = "model/cataract_model.h5"

try:
    model = tf.keras.models.load_model(model_path)
    st.sidebar.success("✅ Cataract model loaded successfully.")
except Exception as e:
    st.sidebar.error(f"❌ Failed to load cataract model: {e}")
    st.stop()

# Title and instructions
st.title("👁️ Cataract Detection")
st.write("Upload an eye image to detect if the cataract is **mature** or **immature**.")

# Upload image
uploaded_file = st.file_uploader("📤 Upload Eye Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    try:
        # Display image
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", use_container_width=True)

        # Preprocess
        img_resized = image.resize((224, 224))
        img_array = np.array(img_resized) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        st.write("🔍 Processing image...")

        # Predict
        prediction = model.predict(img_array)
        pred_value = prediction[0][0]
        st.write(f"🧠 Raw prediction value: `{pred_value:.4f}`")

        # Result
        if pred_value > 0.5:
            st.error(f"🟥 **Mature Cataract Detected** (Confidence: {pred_value * 100:.2f}%)")
        else:
            st.success(f"🟩 **Immature Cataract Detected** (Confidence: {(1 - pred_value) * 100:.2f}%)")

    except Exception as e:
        st.error(f"⚠️ Prediction failed: {e}")
