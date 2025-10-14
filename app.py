import gradio as gr
import numpy as np
from PIL import Image
from tensorflow import keras
import os
import traceback

# -----------------------------
# Safe Model Loader
# -----------------------------
MODEL_PATH = "my_cnn_model.h5"  # or .keras, if that's your file
model = None

def load_model_safely():
    global model
    if model is not None:
        return model

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"❌ Model file not found: '{MODEL_PATH}'.\n"
            "➡ Please upload the file to your Space under the 'Files' tab."
        )
    try:
        model = keras.models.load_model(MODEL_PATH)
    except Exception as e:
        raise RuntimeError(
            f"❌ Failed to load model from {MODEL_PATH}.\n\n"
            f"Error details:\n{traceback.format_exc()}"
        )
    return model

# -----------------------------
# Prediction Function
# -----------------------------
def predict(img: Image.Image):
    try:
        model_instance = load_model_safely()

        # Preprocess image
        img = img.resize((128, 128))  # Adjust this if your model expects another input size
        arr = np.array(img).astype("float32") / 255.0
        arr = np.expand_dims(arr, axis=0)

        # Run prediction
        preds = model_instance.predict(arr)
        probs = {f"Class {i}": float(p) for i, p in enumerate(preds[0])}
        return probs

    except Exception as e:
        # Return readable error to Gradio output
        return {"Error": str(e)}

# -----------------------------
# Gradio Interface
# -----------------------------
iface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Upload Plant Seedling Image"),
    outputs=gr.Label(num_top_classes=5, label="Prediction Results"),
    title="🌿 Plant CNN Classifier",
    description="Upload an image of a plant seedling to classify. "
                "If you see an error, ensure your model file (.h5 or .keras) is uploaded correctly.",
    examples=[],
    theme="default",
)

# -----------------------------
# Launch app
# -----------------------------
if __name__ == "__main__":
    iface.launch(server_name="0.0.0.0", server_port=7860, ssr_mode=False)

