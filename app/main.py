import tensorflow as tf
from fastapi.responses import FileResponse
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from PIL import Image
import numpy as np
import io

app = FastAPI()

MODEL_PATH = "skin_cancer_model.h5"
model = None

def load_model():
    global model
    print(f"Loading model from: {MODEL_PATH}")
    try:
        model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        print("✅ Model loaded successfully.")
    except Exception as e:
        print("❌ ERROR loading model:", e)
        raise RuntimeError(f"Failed to load model: {MODEL_PATH}")

@app.on_event("startup")
def startup_event():
    load_model()
    
@app.get("/")
def home():
    return FileResponse("app/static/index.html")

def preprocess_image(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((64, 64))
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)
    return img

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        image = await file.read()
        img = preprocess_image(image)

        preds = model.predict(img)
        pred_class = int(np.argmax(preds))

        return JSONResponse({"prediction": pred_class})

    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

@app.get("/")
def root():
    return {"status": "API is running"}
