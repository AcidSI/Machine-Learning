"""
Flask API Server — Integrasi Model Hybrid Bi-GRU + FastText (Komdigi).
Mengikuti spesifikasi "Panduan Integrasi Model Hybrid Bi-GRU + FastText ke Flask":
- Mendukung endpoint /health & /api/health
- Mendukung endpoint /predict & /api/predict (menerima kunci JSON 'text', 'tweet', maupun 'kalimat')
- Memuat config_dl.json, tokenizer_ofensif.pkl, model_gru_ofensif.keras, dan new_kamusalay.csv
  satu kali di level global saat server menyala.
"""

import os
from flask import Flask, jsonify, request
from flask_cors import CORS

from model_handler import (
    CONFIG,
    MODEL,
    TOKENIZER,
    SLANG_DICT,
    load_model,
    preprocess_dan_normalisasi,
    predict_text,
    get_model_metadata,
)

app = Flask(__name__)
CORS(app)  # Mengizinkan akses dari antarmuka frontend (React)

# Pastikan model, tokenizer, dan kamus alay dimuat sekali di level global saat server menyala
load_model()


@app.route("/", methods=["GET"])
@app.route("/health", methods=["GET"])
@app.route("/api/health", methods=["GET"])
def health():
    """Endpoint cek status server dan model Hybrid Bi-GRU + FastText."""
    metadata = get_model_metadata()
    return jsonify({
        "status": "ok",
        "model": CONFIG.get("model_name", "Hybrid Bi-GRU + FastText"),
        "service": "Komdigi - Offensive Language Detector API",
        "framework": "Flask",
        "model_ready": MODEL is not None and TOKENIZER is not None,
        "algorithm": metadata.get("algorithm", "Hybrid Bi-GRU + FastText"),
        "model_metadata": metadata,
    })


@app.route("/predict", methods=["POST"])
@app.route("/api/predict", methods=["POST"])
def predict():
    """
    Endpoint prediksi kalimat Ofensif (1) vs Non-Ofensif (0).
    Menerima kunci JSON 'text', 'tweet', maupun 'kalimat' sesuai panduan.
    """
    data = request.get_json(silent=True) or {}
    teks = (
        data.get("text")
        or data.get("tweet")
        or data.get("kalimat")
        or ""
    ).strip()

    if not teks:
        return jsonify({
            "status": "error",
            "message": "Mohon masukkan kalimat terlebih dahulu pada kunci 'text', 'tweet', atau 'kalimat'.",
        }), 400

    if len(teks) > 1000:
        return jsonify({
            "status": "error",
            "message": "Kalimat terlalu panjang (maksimal 1000 karakter).",
        }), 400

    result = predict_text(teks)

    # Mengembalikan format JSON sesuai Bab 6 panduan sekaligus field data untuk React frontend
    return jsonify({
        "input": result["input"],
        "clean_text": result["clean_text"],
        "prediction": result["prediction"],
        "label": result["label"],
        "probability": result["probability"],
        "threshold_used": result["threshold_used"],
        "model": result["model"],
        "status": "success",
        "is_offensive": result["is_offensive"],
        "confidence": result["confidence"],
        "offensive_probability": result["offensive_probability"],
        "educational_tip": result["educational_tip"],
        "data": result,
    })


@app.route("/api/predict-batch", methods=["POST"])
def predict_batch():
    """Mendeteksi beberapa kalimat sekaligus."""
    data = request.get_json(silent=True) or {}
    texts = data.get("texts") or []

    if not isinstance(texts, list) or len(texts) == 0:
        return jsonify({
            "status": "error",
            "message": "Mohon kirimkan daftar kalimat pada atribut 'texts'.",
        }), 400

    results = [predict_text(str(t)) for t in texts[:25] if str(t).strip()]
    offensive_total = sum(1 for r in results if r.get("is_offensive"))

    return jsonify({
        "status": "success",
        "summary": {
            "total": len(results),
            "offensive_count": offensive_total,
            "non_offensive_count": len(results) - offensive_total,
        },
        "results": results,
    })


@app.route("/api/model-info", methods=["GET"])
def get_model_info():
    """Mengambil informasi metadata model Hybrid Bi-GRU + FastText."""
    return jsonify({
        "status": "success",
        "data": {
            "metrics": get_model_metadata(),
        },
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
