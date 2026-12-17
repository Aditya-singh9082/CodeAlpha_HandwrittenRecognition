# Handwritten Character & Word Recognition (Streamlit + Custom CNNs)

Interactive Streamlit web app supporting both handwritten **Digits (0–9)** and **Alphabets (A–Z)** in **Single Character** and **Multi-Character / Word / Number** modes.

## Models Supported

- `my_custom_cnn_model.keras` — Digits (`0–9`, 10 classes)
- `my_emnist_az_model.keras` — EMNIST Alphabets (`A–Z`, 26 classes, mapped via `chr(65 + index)`)

## Features

- **Sidebar Model Mode Selector**: Switch between `Digits (0–9)` and `Alphabets (A–Z)` with cached model loading and dynamic Model Info.
- **Input Mode Toggle**: Switch between `Single Character` (`280×280` canvas) and `Multi-Character / Word / Number` (`560×280` canvas).
- **OpenCV Multi-Character Segmentation**: Uses `cv2.findContours` to detect separate characters, filters tiny noise, sorts left-to-right, and pads/centers each crop into `(1, 28, 28, 1)` to predict words like `CAT` or numbers like `25` / `104`.
- **Upload Image Support**: Upload `.png`, `.jpg`, `.jpeg`, `.bmp`, or `.webp` images with automatic light/dark background handling, shadow illumination normalization, and ruled-line cleanup.
- **Automatic Keras 3 Backend Selection**: Uses TensorFlow when available and healthy, or automatically falls back to PyTorch (`KERAS_BACKEND=torch`).

## Run Locally

```powershell
python3.11 -m streamlit run app.py
```

Or if `streamlit` is on your `PATH` in your active environment:

```powershell
streamlit run app.py
```
