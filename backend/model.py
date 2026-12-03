"""
Alias kompatibilitas ke backend/model_handler.py.
Gunakan model_handler.py sebagai modul utama integrasi:
- backend/models/model_gru_ofensif.keras (Hybrid_BiGRU_FastText)
- backend/models/tokenizer_ofensif.pkl
- backend/models/config_dl.json
- backend/models/new_kamusalay.csv
"""

from model_handler import (
    CONFIG,
    MODEL,
    TOKENIZER,
    SLANG_DICT,
    MODEL_CONFIG,
    MODEL_PATH,
    TOKENIZER_PATH,
    load_model,
    preprocess_dan_normalisasi,
    preprocess_text,
    predict_text,
    get_model_metadata,
)

__all__ = [
    "CONFIG",
    "MODEL",
    "TOKENIZER",
    "SLANG_DICT",
    "MODEL_CONFIG",
    "MODEL_PATH",
    "TOKENIZER_PATH",
    "load_model",
    "preprocess_dan_normalisasi",
    "preprocess_text",
    "predict_text",
    "get_model_metadata",
]
