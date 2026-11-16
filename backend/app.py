"""
Flask API Server untuk Aplikasi Web Edukasi & Deteksi Kalimat Offensive (SapaSantun AI).
"""

import os
from flask import Flask, jsonify, request
from flask_cors import CORS

from dataset import EDUCATIONAL_CONTENT, OFFENSIVE_LEXICON, TRAINING_DATA
from model import detector

app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": "*"}})


@app.route("/", methods=["GET"])
@app.route("/api/health", methods=["GET"])
def health_check():
    """Endpoint cek status server dan model Machine Learning."""
    return jsonify({
        "status": "ok",
        "service": "SapaSantun AI - Offensive Language Detector API",
        "framework": "Flask",
        "model_ready": detector.pipeline is not None,
        "algorithm": detector.metrics.get("algorithm", "TF-IDF + Logistic Regression"),
        "endpoints": [
            "GET  /api/health",
            "POST /api/predict",
            "POST /api/predict-batch",
            "GET  /api/education",
            "GET  /api/model-info",
            "POST /api/train-sample",
        ],
    })


@app.route("/api/predict", methods=["POST"])
def predict_sentence():
    """
    Mendeteksi apakah sebuah kalimat mengandung unsur offensive atau non-offensive.
    Request JSON: { "text": "kalimat yang ingin diuji" }
    """
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()

    if not text:
        return jsonify({
            "status": "error",
            "message": "Mohon masukkan kalimat terlebih dahulu untuk dianalisis.",
        }), 400

    if len(text) > 1000:
        return jsonify({
            "status": "error",
            "message": "Kalimat terlalu panjang (maksimal 1000 karakter).",
        }), 400

    result = detector.predict(text)
    return jsonify({
        "status": "success",
        "data": result,
    })


@app.route("/api/predict-batch", methods=["POST"])
def predict_batch():
    """
    Mendeteksi beberapa kalimat sekaligus.
    Request JSON: { "texts": ["kalimat 1", "kalimat 2"] }
    """
    data = request.get_json(silent=True) or {}
    texts = data.get("texts") or []

    if not isinstance(texts, list) or len(texts) == 0:
        return jsonify({
            "status": "error",
            "message": "Mohon kirimkan daftar kalimat pada atribut 'texts'.",
        }), 400

    results = [detector.predict(str(t)) for t in texts[:25] if str(t).strip()]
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


@app.route("/api/education", methods=["GET"])
def get_education_content():
    """Mengambil materi edukasi anak, kamus kata sopan, dan soal kuis interaktif."""
    lexicon_items = [
        {
            "word": word,
            "category": info["category"],
            "severity": info["severity"],
            "polite_replacement": info["polite_replacement"],
            "explanation": info["explanation"],
        }
        for word, info in OFFENSIVE_LEXICON.items()
    ]
    return jsonify({
        "status": "success",
        "data": {
            **EDUCATIONAL_CONTENT,
            "lexicon": lexicon_items,
        },
    })


@app.route("/api/model-info", methods=["GET"])
def get_model_info():
    """Mengambil informasi arsitektur dan metrik evaluasi model ML."""
    all_samples = list(TRAINING_DATA) + list(detector.custom_samples)
    sample_preview = [
        {"text": item[0], "label": item[1], "category": item[2]}
        for item in all_samples[:12] + all_samples[-12:]
    ]
    return jsonify({
        "status": "success",
        "data": {
            "metrics": detector.metrics,
            "custom_samples_count": len(detector.custom_samples),
            "sample_preview": sample_preview,
        },
    })


@app.route("/api/train-sample", methods=["POST"])
def add_training_sample():
    """
    Menambahkan kalimat baru ke dataset dan melatih ulang model secara instan.
    Request JSON: { "text": "...", "label": 0 | 1, "category": "..." }
    """
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    label = data.get("label")
    category = (data.get("category") or "Kontribusi Guru/Pengguna").strip()

    if not text or label not in (0, 1, "0", "1"):
        return jsonify({
            "status": "error",
            "message": "Kalimat ('text') dan label (0 untuk Sopan, 1 untuk Kasar) wajib diisi.",
        }), 400

    updated_metrics = detector.add_training_sample(text, int(label), category)
    return jsonify({
        "status": "success",
        "message": "Contoh kalimat berhasil ditambahkan dan model ML telah dilatih ulang!",
        "data": {
            "metrics": updated_metrics,
        },
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
