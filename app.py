import gradio as gr
import numpy as np
from PIL import Image
from tensorflow import keras

# ✅ Lazy-load model
MODEL_PATH = "my_cnn_model.keras"
model = None  # initially None

def load_model():
    global model
    if model is None:
        model = keras.models.load_model(MODEL_PATH)
    return model

# ✅ Prediction function
def predict(img: Image.Image):
    model_instance = load_model()  # load only on first request
    img = img.resize((128, 128))  # adjust to your input size
    arr = np.array(img).astype("float32") / 255.0
    arr = np.expand_dims(arr, axis=0)
    preds = model_instance.predict(arr)
    probs = {f"Class {i}": float(p) for i, p in enumerate(preds[0])}
    return probs

# ✅ Gradio interface
iface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs=gr.Label(num_top_classes=5),
    title="Plant CNN Classifier - Local model"
)

if __name__ == "__main__":
    # ⚡ For Spaces: no share, no SSR needed
    iface.launch(server_name="0.0.0.0", server_port=8080)



