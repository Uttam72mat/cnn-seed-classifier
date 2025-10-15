import gradio as gr
import numpy as np
from PIL import Image
from tensorflow import keras
import os, traceback, json

# ==============================
# CONFIG
# ==============================
MODEL_PATH = "my_cnn_model.h5"   # or my_cnn_model.keras
CLASS_NAMES_PATH = "class_names.txt"
IMG_SIZE = (128, 128)

# ==============================
# Load Model + Class Names
# ==============================
model = None
class_names = []

def load_model_safely():
    global model
    if model is not None:
        return model

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"❌ Model file not found at '{MODEL_PATH}'. Please upload it under 'Files'."
        )

    try:
        model = keras.models.load_model(MODEL_PATH)
    except Exception:
        raise RuntimeError(
            f"❌ Failed to load model from {MODEL_PATH}\n\n{traceback.format_exc()}"
        )
    return model

def load_class_names():
    global class_names
    if class_names:
        return class_names

    if os.path.exists(CLASS_NAMES_PATH):
        with open(CLASS_NAMES_PATH, "r") as f:
            names = [line.strip() for line in f.readlines() if line.strip()]
        class_names.extend(names)
    else:
        # fallback: generic labels
        class_names.extend([f"Class {i}" for i in range(model.output_shape[-1])])
    return class_names

# ==============================
# Prediction Function
# ==============================
def predict(img: Image.Image):
    try:
        model_instance = load_model_safely()
        names = load_class_names()

        # Ensure RGB (some uploaded images are RGBA or grayscale)
        img = img.convert("RGB")
        img = img.resize(IMG_SIZE)
        arr = np.array(img, dtype=np.float32) / 255.0
        arr = np.expand_dims(arr, axis=0)

        preds = model_instance.predict(arr)
        preds = preds[0]

        # Create label:prob dict
        probs = {names[i]: float(preds[i]) for i in range(len(names))}

        return probs

    except Exception as e:
        return {"Error": str(e)}

# ==============================
# Gradio Interface
# ==============================
iface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Upload Plant Seedling Image"),
    outputs=gr.Label(num_top_classes=5, label="Top Predictions"),
    title="🌿 Plant Seedling CNN Classifier",
    description=(
        "Upload an image of a plant seedling to classify it among trained categories. "
        "Make sure your model (.h5/.keras) and class_names.txt are uploaded to the Space root."
    ),
    theme="default",
)

if __name__ == "__main__":
    iface.launch(server_name="0.0.0.0", server_port=7860, ssr_mode=False)
