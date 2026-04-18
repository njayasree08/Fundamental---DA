# RadioGraph AI — Setup Guide

## What's in this package

| File | Purpose |
|------|---------|
| `index.html` | Frontend — your original UI, enhanced and wired to Flask |
| `app.py` | Flask backend — mirrors the exact notebook pipeline |
| `predicting-pathologies-in-x-ray-images.ipynb` | Your model training notebook |

---

## Step 1: Install dependencies

```bash
pip install flask flask-cors tensorflow keras opencv-python-headless scikit-learn imbalanced-learn numpy pillow
```

---

## Step 2: Train the model and save weights

Open the notebook and add this one line at the very end (after `vgg16network(...)` runs):

```python
# Save the trained model
model.save('rgi_model.h5')
```

Place `rgi_model.h5` in the **same folder** as `app.py`.

> **No weights yet?** `app.py` will still start — it builds the untrained architecture
> so you can verify the connection. Predictions won't be meaningful until you add real weights.

---

## Step 3: Start the Flask backend

```bash
python app.py
```

You should see:
```
RadioGraph AI — Flask Backend
Backend running at http://localhost:5000
```

---

## Step 4: Open the frontend

Open `index.html` in your browser (double-click it, or serve it):

```bash
python -m http.server 8080
# then visit http://localhost:8080/index.html
```

The green **"Backend + Model ready ✓"** pill will appear in the top-right corner.

---

## How the connection works

```
index.html
  └─ User uploads X-ray image
  └─ JavaScript: POST /predict  (multipart/form-data, field: "image")
        │
        ▼
app.py  (Flask, port 5000)
  └─ Decodes image bytes
  └─ cv2.resize(128, 128)          ← same as notebook proc_images()
  └─ img / 255.0                   ← same as notebook cell 23
  └─ img -= img.mean()             ← samplewise_center=True (ImageDataGenerator)
  └─ model.predict(x)              ← CNN or VGG16 from rgi_model.h5
  └─ Returns JSON:
       {
         "status": "ok",
         "result": {
           "findings": [ { pathology, probability, severity, class_id }, ... ],
           "top_prediction": "Consolidation",
           "top_probability": 72.4,
           "no_finding_probability": 8.1,
           "model_architecture": "...",
           ...
         }
       }
        │
        ▼
index.html
  └─ Renders result cards with probability bars
  └─ Shows top prediction banner
  └─ Displays class IDs matching dict_characters from notebook
```

---

## Class mapping (from notebook cell 19)

```python
dict_characters = {
    1: 'Consolidation',
    2: 'Infiltration',
    3: 'Pneumothorax',
    4: 'Effusion',
    5: 'Nodule Mass',
    6: 'Atelectasis',
    7: 'Other Rare Classes'   # Edema, Emphysema, Fibrosis, Pneumonia,
                               # Pleural Thickening, Cardiomegaly, Hernia
}
```

Class 0 (No Finding) was excluded from training labels in `proc_images()` — its softmax output is still shown on the results page as an indicator.

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| "Backend offline" in browser | Run `python app.py` first |
| "Untrained weights" warning | Save model from notebook: `model.save('rgi_model.h5')` |
| CORS error in browser console | `pip install flask-cors` (app.py handles this automatically) |
| TensorFlow not found | `pip install tensorflow` |
| Port conflict | Edit `app.run(port=5000)` in app.py, update URL in index.html |
