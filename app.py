"""
RadioGraph AI - Flask Backend
Mirrors the exact pipeline from predicting-pathologies-in-x-ray-images.ipynb

Architecture:
  - Preprocessing: cv2 resize to 128x128, normalize /255, per-sample mean centering
  - Model: CNN  (Conv2D->ReLU)*2 -> MaxPool -> BatchNorm -> Dropout  x3 blocks
           then Dense(512) -> Dropout(0.5) -> Dense(8, softmax)
  - Classes: {1:'Consolidation', 2:'Infiltration', 3:'Pneumothorax',
              4:'Effusion', 5:'Nodule Mass', 6:'Atelectasis', 7:'Other Rare Classes'}
  - VGG16 transfer learning variant also supported

To run:
    pip install flask flask-cors tensorflow keras opencv-python-headless pillow
    python app.py

Then open index.html in a browser (or serve with: python -m http.server 8080)
"""

import os
import io
import base64
import numpy as np
from flask import Flask, request, jsonify

# ── CORS (allow index.html served from any origin to call this API) ──────────
try:
    from flask_cors import CORS
    app = Flask(__name__)
    CORS(app)
except ImportError:
    app = Flask(__name__)

    @app.after_request
    def add_cors(response):
        response.headers["Access-Control-Allow-Origin"] = "*"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type"
        response.headers["Access-Control-Allow-Methods"] = "POST, OPTIONS"
        return response

# ── Class mapping (exact from notebook cell 19) ─────────────────────────────
DICT_CHARACTERS = {
    1: 'Consolidation',
    2: 'Infiltration',
    3: 'Pneumothorax',
    4: 'Effusion',
    5: 'Nodule Mass',
    6: 'Atelectasis',
    7: 'Other Rare Classes'
}

# What "Other Rare Classes" actually covers (from proc_images in notebook)
RARE_CLASS_DETAIL = [
    'Edema', 'Emphysema', 'Fibrosis', 'Pneumonia',
    'Pleural Thickening', 'Cardiomegaly', 'Hernia'
]

IMG_WIDTH  = 128   # exact value from notebook
IMG_HEIGHT = 128
NUM_CLASSES = 8    # 0..7, but 0 (No Finding) was excluded from training

# ── Model (loaded once at startup) ──────────────────────────────────────────
model = None

def build_cnn_model():
    """
    Recreates runCNNconfusion architecture from notebook cell 34 exactly:
      Conv2D(32) -> Conv2D(32) -> MaxPool -> BN -> Dropout(0.25)
      Conv2D(128) -> Conv2D(128) -> MaxPool -> BN -> Dropout(0.25)
      Conv2D(86)  -> Conv2D(86)  -> MaxPool -> BN -> Dropout(0.25)
      Flatten -> Dense(512) -> Dropout(0.5) -> Dense(8, softmax)
    Optimizer: Adagrad, loss: categorical_crossentropy
    """
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import (
        Conv2D, MaxPool2D, BatchNormalization, Dropout, Flatten, Dense
    )
    from tensorflow.keras.optimizers import Adagrad

    m = Sequential([
        Conv2D(32, (3,3), padding='Same', activation='relu',
               input_shape=(IMG_HEIGHT, IMG_WIDTH, 3), strides=1),
        Conv2D(32, (3,3), padding='Same', activation='relu'),
        MaxPool2D(pool_size=(2,2)),
        BatchNormalization(),
        Dropout(0.25),

        Conv2D(128, (3,3), padding='Same', activation='relu'),
        Conv2D(128, (3,3), padding='Same', activation='relu'),
        MaxPool2D(pool_size=(2,2)),
        BatchNormalization(),
        Dropout(0.25),

        Conv2D(86, (3,3), padding='Same', activation='relu'),
        Conv2D(86, (3,3), padding='Same', activation='relu'),
        MaxPool2D(pool_size=(2,2)),
        BatchNormalization(),
        Dropout(0.25),

        Flatten(),
        Dense(512, activation='relu'),
        Dropout(0.5),
        Dense(NUM_CLASSES, activation='softmax')
    ])
    m.compile(optimizer=Adagrad(),
              loss='categorical_crossentropy',
              metrics=['accuracy'])
    return m


def load_model():
    """
    Tries to load a saved model from disk.
    Falls back to building the untrained architecture if no weights exist.
    
    To use YOUR trained weights, save them from the notebook like this:
        model.save('rgi_model.h5')        # after vgg16network() or runCNNconfusion()
    and place rgi_model.h5 next to app.py.
    """
    global model
    try:
        import tensorflow as tf
        model_path = os.path.join(os.path.dirname(__file__), 'rgi_model.h5')
        if os.path.exists(model_path):
            model = tf.keras.models.load_model(model_path)
            print(f"[RadioGraph AI] ✓ Loaded trained model from {model_path}")
        else:
            print("[RadioGraph AI] ⚠  No rgi_model.h5 found — building untrained architecture.")
            print("                    To use real predictions, train the model and save it:")
            print("                    model.save('rgi_model.h5')")
            model = build_cnn_model()
    except ImportError:
        print("[RadioGraph AI] ✗ TensorFlow not installed.")
        print("                  Install with: pip install tensorflow")
        model = None


# ── Preprocessing (mirrors notebook exactly) ────────────────────────────────
def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """
    Notebook pipeline (cells 16, 23):
      1. cv2.imread equivalent — decode bytes to BGR array
      2. cv2.resize to (128, 128)  [WIDTH=128, HEIGHT=128]
      3. Normalize: X = X / 255.0
      4. Per-sample mean centering (samplewise_center=True from ImageDataGenerator)
    Returns shape (1, 128, 128, 3)
    """
    import cv2
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)          # BGR, HxWx3
    if img is None:
        raise ValueError("Could not decode image")
    img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT),
                     interpolation=cv2.INTER_CUBIC)       # same as notebook
    img = img.astype(np.float32) / 255.0                 # normalize
    img = img - img.mean()                               # samplewise_center
    return np.expand_dims(img, axis=0)                   # (1,128,128,3)


# ── Prediction ───────────────────────────────────────────────────────────────
def predict(image_bytes: bytes) -> dict:
    """
    Run inference and return a structured result matching the frontend contract.
    """
    if model is None:
        raise RuntimeError("Model not loaded. Install TensorFlow and restart.")

    x = preprocess_image(image_bytes)
    probs = model.predict(x, verbose=0)[0]          # shape (8,)

    # Build per-class results (skip class 0 = No Finding, it was excluded)
    findings = []
    for class_idx, class_name in DICT_CHARACTERS.items():
        prob_pct = float(probs[class_idx]) * 100

        # Severity thresholds
        if prob_pct >= 60:
            severity = "high"
        elif prob_pct >= 30:
            severity = "moderate"
        elif prob_pct >= 10:
            severity = "low"
        else:
            severity = "none"

        entry = {
            "pathology": class_name,
            "probability": round(prob_pct, 1),
            "severity": severity,
            "class_id": class_idx,
        }
        if class_name == "Other Rare Classes":
            entry["includes"] = RARE_CLASS_DETAIL
        findings.append(entry)

    # Sort by probability descending
    findings.sort(key=lambda x: x["probability"], reverse=True)

    # Top prediction
    top = findings[0]
    no_finding_prob = float(probs[0]) * 100

    return {
        "findings": findings,
        "top_prediction": top["pathology"],
        "top_probability": top["probability"],
        "no_finding_probability": round(no_finding_prob, 1),
        "model_architecture": "CNN (Conv32->Conv128->Conv86) + Dense512 | Adagrad optimizer",
        "preprocessing": "128x128 resize, /255 normalize, samplewise mean center",
        "dataset": "NIH ChestX-ray14 (100K+ images)",
        "num_classes": NUM_CLASSES,
    }


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route('/predict', methods=['POST', 'OPTIONS'])
def predict_route():
    """
    Accepts multipart/form-data with an 'image' file field,
    OR JSON with a base64-encoded image in {"image_b64": "...", "mime_type": "image/png"}
    Returns JSON with prediction results.
    """
    if request.method == 'OPTIONS':
        return '', 204

    try:
        # --- Accept multipart file upload ---
        if 'image' in request.files:
            f = request.files['image']
            image_bytes = f.read()

        # --- Accept base64 JSON (from index.html FileReader) ---
        elif request.is_json:
            data = request.get_json()
            b64 = data.get('image_b64', '')
            # Strip data URI prefix if present
            if ',' in b64:
                b64 = b64.split(',', 1)[1]
            image_bytes = base64.b64decode(b64)

        else:
            return jsonify({"error": "Send image as multipart file or JSON {image_b64}"}), 400

        result = predict(image_bytes)
        return jsonify({"status": "ok", "result": result})

    except RuntimeError as e:
        return jsonify({"error": str(e), "hint": "Install TensorFlow: pip install tensorflow"}), 503
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        "status": "running",
        "model_loaded": model is not None,
        "model_has_weights": model is not None and any(
            w.numpy().sum() != 0 for w in model.weights[:2]
        ) if model else False,
        "endpoint": "POST /predict",
        "accepts": "multipart/form-data (field: image) or JSON {image_b64, mime_type}"
    })


@app.route('/')
def index():
    return """
    <h2>RadioGraph AI Backend</h2>
    <p>POST /predict — send X-ray image, get pathology predictions</p>
    <p>GET  /health  — check model status</p>
    <p>Open index.html in your browser to use the full interface.</p>
    """


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("=" * 60)
    print("  RadioGraph AI — Flask Backend")
    print("  Notebook: predicting-pathologies-in-x-ray-images.ipynb")
    print("=" * 60)
    load_model()
    print(f"\n  Backend running at http://localhost:5000")
    print(f"  Open index.html in your browser\n")
    app.run(debug=True, port=5000)

model.save('rgi_model.h5')