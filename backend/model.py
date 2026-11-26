"""
Alias kompatibilitas ke backend/model_handler.py.
Gunakan model_handler.py sebagai modul utama integrasi model_gru_ofensif.keras & tokenizer_ofensif.pkl.
"""

from model_handler import (
    MODEL,
    TOKENIZER,
    MODEL_CONFIG,
    MODEL_PATH,
    TOKENIZER_PATH,
    load_model,
    preprocess_text,
    predict_text,
    get_model_metadata,
)

# Alias kompatibilitas
VECTORIZER = TOKENIZER
VECTORIZER_PATH = TOKENIZER_PATH

__all__ = [
    "MODEL",
    "TOKENIZER",
    "VECTORIZER",
    "MODEL_CONFIG",
    "MODEL_PATH",
    "TOKENIZER_PATH",
    "VECTORIZER_PATH",
    "load_model",
    "preprocess_text",
    "predict_text",
    "get_model_metadata",
]
