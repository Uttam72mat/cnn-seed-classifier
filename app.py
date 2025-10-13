import os
import gradio as gr
import numpy as np
from PIL import Image
from tensorflow import keras

# -----------------------------
# Lazy-load model (first request)
# -----------------------------
MODEL_PATH = "my_cnn_model.h5"  # use the saved model file
model = None

def load_model():
    global model
    if model is None:
        model = keras.models.load_model(MODEL_PATH)
    return model

# -----------------------------
# Prediction function
# -----------------------------
def predict(img: Image.Image):
    model_instance = load_model()  # lazy-load
    # Preprocess image
    img = img.resize((128, 128))  # adjust to your model input
    arr = np.array(img).astype("float32") / 255.0
    arr = np.expand_dims(arr, axis=0)
    # Predict
    preds = model_instance.predict(arr)
    probs = {f"Class {i}": float(p) for i, p in enumerate(preds[0])}
    return probs

# -----------------------------
# Gradio Interface
# -----------------------------
iface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs=gr.Label(num_top_classes=5),
    title="Plant CNN Classifier",
    description="Upload an image of a plant seedling to classify."
)

# -----------------------------
# Launch app
# -----------------------------
if __name__ == "__main__":
    # Use the port assigned by Hugging Face (defaults to 7860)
    iface.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
        ssr_mode=False
    )

