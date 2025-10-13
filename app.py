import gradio as gr
import numpy as np
from PIL import Image
from tensorflow import keras
import os
import pickle

# 🔹 Make sure this matches the actual uploaded filename
MODEL_FILENAME = "my_cnn_model.keras"
CLASS_NAMES_FILENAME = "class_names.pkl"  # optional

# 🔹 Load model (file must exist in repo)
model = keras.models.load_model(MODEL_FILENAME)

# 🔹 Load class names if available
if os.path.exists(CLASS_NAMES_FILENAME):
    with open(CLASS_NAMES_FILENAME, "rb") as f:
        class_names = pickle.load(f)
else:
    class_names = [str(i) for i in range(model.output_shape[-1])]

def predict(img: Image.Image):
    img = img.resize((128, 128))
    arr = np.array(img).astype("float32") / 255.0
    arr = np.expand_dims(arr, axis=0)
    preds = model.predict(arr)
    idx = int(np.argmax(preds, axis=-1)[0])
    probs = {class_names[i]: float(preds[0][i]) for i in range(len(class_names))}
    return probs

iface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs=gr.Label(num_top_classes=5),
    title="Plant CNN Classifier"
)

if __name__ == "__main__":
    iface.launch(server_name="0.0.0.0", server_port=8080)
