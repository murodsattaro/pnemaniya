from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
import numpy as np
from PIL import Image
import io

app = FastAPI(
    title="Pneumonia Detection API",
    description="CNN-based Chest X-Ray Analysis for Pneumonia Detection",
    version="1.0"
)

# CORS for development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model variable
model = None

@app.on_event("startup")
async def load_model():
    global model
    try:
        import tensorflow as tf
        model = tf.keras.models.load_model('best_pneumonia_model.h5')
        print("✅ Model loaded successfully!")
        model = tf.keras.models.load_model('best_pneumonia_model.h5')
        print("✅ Model loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading model: {str(e)}")

@app.get("/")
async def root():
    return {
        "message": "Welcome to Pneumonia Detection API",
        "endpoints": {
            "/predict": "POST - Upload X-ray image for prediction",
            "/health": "GET - Check API health"
        },
        "documentation": "/docs"
    }

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "tensorflow_version": tf.__version__
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if model is None:
        return {"error": "Model not loaded. Check server logs."}
    
    try:
        # Read image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert('L')
        
        # Preprocess
        img_resized = image.resize((150, 150))
        img_array = np.array(img_resized) / 255.0
        img_array = np.expand_dims(img_array, axis=[0, -1])
        
        # Predict
        prediction = model.predict(img_array)[0][0]
        
        # Results
        result = {
            "prediction": float(prediction),
            "class": "PNEUMONIA" if prediction > 0.5 else "NORMAL",
            "confidence": float(prediction * 100) if prediction > 0.5 else float((1 - prediction) * 100),
            "interpretation": (
                "High probability of pneumonia - immediate medical attention recommended"
                if prediction > 0.5 else 
                "Appears normal - consult doctor for confirmation"
            ),
            "disclaimer": "This is an AI prediction for educational purposes only. Not a medical diagnosis."
        }
        
        return result
        
    except Exception as e:
        return {"error": str(e)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)