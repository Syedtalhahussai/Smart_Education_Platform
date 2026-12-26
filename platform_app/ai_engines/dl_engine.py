from pathlib import Path
from importlib import import_module
from typing import Any

import numpy as np

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None

try:
    load_model = import_module("tensorflow.keras.models").load_model
except ImportError:  # pragma: no cover
    load_model = None


def predict_document_or_handwriting(image_path: Path, model_path: Path) -> dict[str, Any]:
    """Runs DL model inference on an uploaded image with safe fallback if unavailable."""
    path = Path(image_path)
    if not path.exists():
        return {"status": "error", "message": "Uploaded image not found."}

    if Image is None:
        return {
            "status": "fallback",
            "prediction": "Document / Notes Scan",
            "confidence": 0.65,
            "note": "Pillow is not installed; returned heuristic classification.",
        }

    try:
        with Image.open(path) as img:
            gray = img.convert("L").resize((64, 64))
            arr = np.asarray(gray, dtype=np.float32) / 255.0
            brightness = float(arr.mean())
            contrast = float(arr.std())
    except Exception as exc:
        return {"status": "error", "message": f"Image read failed: {exc}"}

    if load_model is not None and Path(model_path).exists():
        try:
            model = load_model(model_path, compile=False)
            input_shape = model.input_shape
            if len(input_shape) == 4:
                h = input_shape[1] or 64
                w = input_shape[2] or 64
                c = input_shape[3] or 1
                with Image.open(path) as img:
                    mode = "RGB" if c == 3 else "L"
                    resized = img.convert(mode).resize((w, h))
                    x = np.asarray(resized, dtype=np.float32) / 255.0
                    if c == 1:
                        x = np.expand_dims(x, axis=-1)
                    x = np.expand_dims(x, axis=0)
            else:
                x = arr.reshape(1, -1)

            preds = model.predict(x, verbose=0)
            probs = np.asarray(preds).reshape(-1)
            idx = int(np.argmax(probs)) if probs.size > 1 else 0
            conf = float(np.max(probs)) if probs.size > 1 else float(probs[0])
            labels = ["Handwritten Notes", "Printed Document", "Diagram / Formula Sheet"]
            label = labels[idx % len(labels)]
            return {
                "status": "keras-model",
                "prediction": label,
                "confidence": round(max(0.0, min(1.0, conf)), 3),
                "class_index": idx,
            }
        except Exception as exc:
            fallback_note = f"Keras inference fallback ({exc})"
    else:
        fallback_note = "dl_model.h5 or TensorFlow not available; used image feature heuristic."

    if contrast > 0.25 and brightness < 0.85:
        label = "Handwritten Notes / Answer Sheet"
        conf = 0.78
    elif brightness >= 0.85:
        label = "Scanned Printed Document"
        conf = 0.74
    else:
        label = "Educational Diagram / Slide"
        conf = 0.71

    return {
        "status": "heuristic-fallback",
        "prediction": label,
        "confidence": conf,
        "brightness": round(brightness, 3),
        "contrast": round(contrast, 3),
        "note": fallback_note,
    }