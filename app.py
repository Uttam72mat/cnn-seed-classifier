# app.py
import gradio as gr
import numpy as np
from PIL import Image
from tensorflow import keras

# ✅ Load your model
MODEL_PATH = "my_cnn_model.keras"  # make sure this file exists in the same directory
model = keras.models.load_model(MODEL_PATH)

# ✅ Define prediction function
def predict(img: Image.Image):
    img = img.resize((128, 128))  # change if your model uses a different input size
    arr = np.array(img).astype("float32") / 255.0  # normalize if trained that way
    arr = np.expand_dims(arr, axis=0)
    preds = model.predict(arr)
    probs = {f"Class {i}": float(p) for i, p in enumerate(preds[0])}
    return probs

# ✅ Create Gradio interface
iface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs=gr.Label(num_top_classes=5),
    title="Plant CNN Classifier - Local model"
)

if __name__ == "__main__":
    iface.launch(server_name="0.0.0.0", server_port=8080, share=True)


