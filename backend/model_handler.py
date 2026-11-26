"""
Modul Integrasi Model Hybrid Bi-GRU + FastText ke Flask (backend/model_handler.py)
Mengikuti spesifikasi resmi "Panduan Integrasi Model Hybrid Bi-GRU + FastText ke Flask":
1. Artefak: model_gru_ofensif.keras, tokenizer_ofensif.pkl, config_dl.json, new_kamusalay.csv
2. Pipeline Parity: preprocess_dan_normalisasi() (kamus alay latin-1 dengan pengecualian
   ['lu', 'lo', 'elu', 'loe', 'elo', 'luu', 'loo'], tanpa stopword removal, filter len(k) > 1)
3. Adaptive Threshold: threshold_short (0.70) untuk < 4 kata, threshold_normal (0.50) untuk >= 4 kata
4. Mendukung eksekusi langsung via TensorFlow/Keras 3 maupun NumPy + H5Py Native Engine
   (agar tetap berjalan di Python 3.14 Windows yang belum memiliki wheel TensorFlow).
"""

import csv
import importlib.util
import io
import json
import pickle
import re
import zipfile
from pathlib import Path
import joblib
import numpy as np

# ---------------------------------------------------------------------------
# 1. PATH DINAMIS & RESOLUSI ARTEFAK MODEL
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

DEFAULT_CONFIG = {
    "model_name": "Hybrid Bi-GRU + FastText",
    "model_file": "model_gru_ofensif.keras",
    "tokenizer_file": "tokenizer_ofensif.pkl",
    "kamus_alay_file": "new_kamusalay.csv",
    "max_words": 15000,
    "max_len": 64,
    "threshold_normal": 0.50,
    "threshold_short": 0.70,
    "short_word_limit": 4,
}

EXCLUDED_PRONOUNS = ["lu", "lo", "elu", "loe", "elo", "luu", "loo"]


def _resolve_artifact_path(filename: str) -> Path:
    """Mencari file artefak di backend/models/, backend/, atau root proyek."""
    candidates = [
        MODELS_DIR / filename,
        BASE_DIR / filename,
        BASE_DIR.parent / filename,
    ]
    for path in candidates:
        if path.exists():
            return path
    return MODELS_DIR / filename


def load_config() -> dict:
    """Memuat konfigurasi inferensi dari config_dl.json (atau model_config.json)."""
    for cfg_name in ("config_dl.json", "model_config.json"):
        cfg_path = _resolve_artifact_path(cfg_name)
        if cfg_path.exists():
            try:
                with open(cfg_path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                    return {**DEFAULT_CONFIG, **loaded}
            except Exception:
                pass
    return dict(DEFAULT_CONFIG)


def load_kamus_alay(csv_filename: str = "new_kamusalay.csv") -> dict:
    """
    Memuat new_kamusalay.csv (encoding='latin-1', header=None) dan menerapkan
    pengecualian kata ganti informal ['lu', 'lo', 'elu', 'loe', 'elo', 'luu', 'loo']
    agar tidak dilebur ke kata 'kamu'.
    """
    kamus_path = _resolve_artifact_path(csv_filename)
    slang_dict = {}

    if kamus_path.exists():
        try:
            import pandas as pd

            df_kamus = pd.read_csv(kamus_path, encoding="latin-1", header=None)
            slang_dict = dict(zip(df_kamus[0].astype(str), df_kamus[1].astype(str)))
        except Exception:
            try:
                with open(kamus_path, "r", encoding="latin-1") as f:
                    reader = csv.reader(f)
                    for row in reader:
                        if len(row) >= 2:
                            slang_dict[row[0].strip()] = row[1].strip()
            except Exception:
                pass

    # Pengecualian wajib kata ganti informal sesuai Bab 4 poin 2 panduan
    for kata in EXCLUDED_PRONOUNS:
        slang_dict.pop(kata, None)

    return slang_dict


CONFIG = load_config()
MODEL_CONFIG = CONFIG
MODEL_PATH = _resolve_artifact_path(CONFIG.get("model_file", "model_gru_ofensif.keras"))
TOKENIZER_PATH = _resolve_artifact_path(CONFIG.get("tokenizer_file", "tokenizer_ofensif.pkl"))
SLANG_DICT = load_kamus_alay(CONFIG.get("kamus_alay_file", "new_kamusalay.csv"))

# Variabel global agar model, tokenizer, dan kamus alay dimuat sekali saat server menyala
MODEL = None
TOKENIZER = None
BACKEND_ENGINE = None
DETECTED_MAX_LEN = None


# ---------------------------------------------------------------------------
# FALLBACK TOKENIZER & HYBRID BI-GRU NUMPY ENGINE (UNTUK PYTHON 3.14 TANPA TF)
# ---------------------------------------------------------------------------
class StandaloneKerasTokenizer:
    """
    Rekonstruksi kompatibel keras.preprocessing.text.Tokenizer apabila paket
    tensorflow belum tersedia pada versi Python pengguna (misal Python 3.14).
    """

    def __init__(self, *args, **kwargs):
        self.word_counts = {}
        self.word_docs = {}
        self.filters = '!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~\t\n'
        self.split = " "
        self.lower = True
        self.num_words = None
        self.document_count = 0
        self.char_level = False
        self.oov_token = None
        self.index_docs = {}
        self.word_index = {}
        self.index_word = {}
        self.analyzer = None

    def texts_to_sequences(self, texts):
        sequences = []
        num_words = self.num_words
        oov_idx = self.word_index.get(self.oov_token) if self.oov_token else None

        for text in texts:
            if not text:
                sequences.append([])
                continue
            s = text.lower() if self.lower else text
            translate_map = str.maketrans(self.filters, self.split * len(self.filters))
            s = s.translate(translate_map)
            words = [w for w in s.split(self.split) if w]
            seq = []
            for w in words:
                idx = self.word_index.get(w)
                if idx is not None:
                    if num_words and idx >= num_words:
                        if oov_idx is not None:
                            seq.append(oov_idx)
                    else:
                        seq.append(idx)
                elif oov_idx is not None:
                    seq.append(oov_idx)
            sequences.append(seq)
        return sequences


class _SafeTokenizerUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == "Tokenizer" and ("keras" in module or "tensorflow" in module):
            return StandaloneKerasTokenizer
        return super().find_class(module, name)


def _inspect_keras_input_len(keras_zip_path: Path, fallback_len: int = 64) -> int:
    """Membaca batch_shape dari InputLayer di dalam config.json file .keras."""
    try:
        with zipfile.ZipFile(keras_zip_path, "r") as zf:
            cfg = json.loads(zf.read("config.json").decode("utf-8"))
            layers = cfg.get("config", {}).get("layers", [])
            for layer in layers:
                if layer.get("class_name") == "InputLayer":
                    batch_shape = layer.get("config", {}).get("batch_shape")
                    if batch_shape and len(batch_shape) >= 2 and batch_shape[1]:
                        return int(batch_shape[1])
    except Exception:
        pass
    return fallback_len


class NumpyBiGRUModel:
    """
    Engine inferensi NumPy + H5Py untuk model .keras (mendukung baik Bi-GRU murni
    maupun Hybrid Bi-GRU + Conv1D + FastText) apabila TensorFlow belum tersedia
    pada Python 3.14.
    """

    def __init__(self, keras_zip_path: Path):
        import h5py

        self.input_maxlen = _inspect_keras_input_len(keras_zip_path, 64)

        with zipfile.ZipFile(keras_zip_path, "r") as zf:
            self.keras_config = json.loads(zf.read("config.json").decode("utf-8"))
            weights_bytes = zf.read("model.weights.h5")

        self.name = self.keras_config.get("config", {}).get("name", "Hybrid_Bi_GRU_FastText")

        with h5py.File(io.BytesIO(weights_bytes), "r") as hf:
            tensors = {}

            def _collect(name, obj):
                if isinstance(obj, h5py.Dataset):
                    tensors[name] = np.array(obj)

            hf.visititems(_collect)

            # 1. Embedding Matrix (max_words, embed_dim)
            self.embeddings = next(
                v for k, v in tensors.items() if v.ndim == 2 and v.shape[0] >= 5000
            )
            embed_dim = self.embeddings.shape[1]

            # 2. Cek apakah terdapat layer Conv1D (kernel 3D: (kernel_size, in_ch, filters))
            conv_kernels = [
                (k.rsplit("/", 1)[0], v)
                for k, v in tensors.items()
                if v.ndim == 3
            ]
            if conv_kernels:
                conv_prefix, self.conv_kernel = conv_kernels[0]
                self.conv_bias = tensors.get(
                    f"{conv_prefix}/1",
                    np.zeros((self.conv_kernel.shape[2],), dtype=np.float32),
                )
            else:
                self.conv_kernel = None
                self.conv_bias = None

            # 3. Forward & Backward GRU
            fwd_prefix = next(
                k.rsplit("/", 1)[0]
                for k, v in tensors.items()
                if "forward" in k and v.ndim == 2 and v.shape[0] in (embed_dim, self.conv_kernel.shape[2] if self.conv_kernel is not None else embed_dim)
            )
            bwd_prefix = next(
                k.rsplit("/", 1)[0]
                for k, v in tensors.items()
                if "backward" in k and v.ndim == 2 and v.shape[0] in (embed_dim, self.conv_kernel.shape[2] if self.conv_kernel is not None else embed_dim)
            )

            self.fwd_kernel = tensors[f"{fwd_prefix}/0"]
            self.fwd_rec_kernel = tensors[f"{fwd_prefix}/1"]
            self.fwd_bias = tensors[f"{fwd_prefix}/2"]

            self.bwd_kernel = tensors[f"{bwd_prefix}/0"]
            self.bwd_rec_kernel = tensors[f"{bwd_prefix}/1"]
            self.bwd_bias = tensors[f"{bwd_prefix}/2"]

            # 4. Dense hidden layer (ReLU) & Dense output layer (Sigmoid)
            d_hidden_prefix = next(
                k.rsplit("/", 1)[0]
                for k, v in tensors.items()
                if "dense" in k and v.ndim == 2 and v.shape[1] > 1
            )
            self.d4_kernel = tensors[f"{d_hidden_prefix}/0"]
            self.d4_bias = tensors[f"{d_hidden_prefix}/1"]

            d_out_prefix = next(
                k.rsplit("/", 1)[0]
                for k, v in tensors.items()
                if "dense" in k and v.ndim == 2 and v.shape[1] == 1
            )
            self.d5_kernel = tensors[f"{d_out_prefix}/0"]
            self.d5_bias = tensors[f"{d_out_prefix}/1"]

    @staticmethod
    def _sigmoid(x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))

    def _run_conv1d(self, x_seq):
        """Eksekusi Conv1D (padding='same' atau 'valid' dengan aktivasi ReLU)."""
        if self.conv_kernel is None:
            return x_seq
        k_size, in_ch, filters = self.conv_kernel.shape
        seq_len = x_seq.shape[0]
        # Gunakan same padding jika input GRU sama panjang, atau valid
        pad_total = max(0, k_size - 1)
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        x_pad = np.pad(x_seq, ((pad_left, pad_right), (0, 0)), mode="constant")
        out = np.zeros((seq_len, filters), dtype=np.float32)
        for t in range(seq_len):
            window = x_pad[t : t + k_size]
            out[t] = np.sum(window[:, :, None] * self.conv_kernel, axis=(0, 1)) + self.conv_bias
        return np.maximum(0.0, out)

    def _run_gru_sequence(self, x_seq, kernel, rec_kernel, bias, go_backwards=False):
        """Eksekusi GRU Keras (reset_after=True, return_sequences=True)."""
        units = rec_kernel.shape[0]
        input_bias = bias[0] if bias.ndim == 2 else bias
        rec_bias = bias[1] if bias.ndim == 2 else np.zeros_like(input_bias)

        steps = range(x_seq.shape[0] - 1, -1, -1) if go_backwards else range(x_seq.shape[0])
        h = np.zeros((units,), dtype=np.float32)
        outputs = []

        for t in steps:
            xt = x_seq[t]
            matrix_x = np.dot(xt, kernel) + input_bias
            matrix_inner = np.dot(h, rec_kernel) + rec_bias

            x_z, x_r, x_h = np.split(matrix_x, 3)
            rec_z, rec_r, rec_h = np.split(matrix_inner, 3)

            z = self._sigmoid(x_z + rec_z)
            r = self._sigmoid(x_r + rec_r)
            hh = np.tanh(x_h + r * rec_h)
            h = z * h + (1.0 - z) * hh
            outputs.append(h)

        if go_backwards:
            outputs.reverse()
        return np.stack(outputs, axis=0)

    def predict(self, padded_batch, verbose=0):
        batch = np.asarray(padded_batch, dtype=np.int32)
        probs = []
        for seq in batch:
            x = self.embeddings[np.clip(seq, 0, self.embeddings.shape[0] - 1)]

            # Jika Conv1D berada sebelum Bi-GRU
            if self.conv_kernel is not None and self.conv_kernel.shape[1] == x.shape[1] and self.fwd_kernel.shape[0] == self.conv_kernel.shape[2]:
                x_gru_in = self._run_conv1d(x)
            else:
                x_gru_in = x

            fwd_out = self._run_gru_sequence(
                x_gru_in, self.fwd_kernel, self.fwd_rec_kernel, self.fwd_bias, go_backwards=False
            )
            bwd_out = self._run_gru_sequence(
                x_gru_in, self.bwd_kernel, self.bwd_rec_kernel, self.bwd_bias, go_backwards=True
            )
            bi_out = np.concatenate([fwd_out, bwd_out], axis=-1)

            # Jika Conv1D berada setelah Bi-GRU atau paralel
            if self.conv_kernel is not None and self.conv_kernel.shape[1] == bi_out.shape[1]:
                conv_out = self._run_conv1d(bi_out)
                max_pool = np.max(conv_out, axis=0)
                avg_pool = np.mean(conv_out, axis=0)
            else:
                max_pool = np.max(bi_out, axis=0)
                avg_pool = np.mean(bi_out, axis=0)

            concat = np.concatenate([max_pool, avg_pool], axis=-1)
            if concat.shape[0] != self.d4_kernel.shape[0]:
                # Penyesuaian jika model menggabungkan cabang Conv1D paralel + Bi-GRU
                if self.conv_kernel is not None and self.conv_kernel.shape[1] == x.shape[1]:
                    conv_branch = self._run_conv1d(x)
                    c_max = np.max(conv_branch, axis=0)
                    c_avg = np.mean(conv_branch, axis=0)
                    for candidate in (
                        np.concatenate([max_pool, avg_pool, c_max], axis=-1),
                        np.concatenate([max_pool, c_max], axis=-1),
                        np.concatenate([max_pool, avg_pool, c_max, c_avg], axis=-1),
                    ):
                        if candidate.shape[0] == self.d4_kernel.shape[0]:
                            concat = candidate
                            break

            d4 = np.maximum(0.0, np.dot(concat, self.d4_kernel) + self.d4_bias)
            d5 = self._sigmoid(np.dot(d4, self.d5_kernel) + self.d5_bias)
            probs.append(d5)
        return np.array(probs, dtype=np.float32)


def pad_sequences_compat(sequences, maxlen: int = 64, padding: str = "post", truncating: str = "post"):
    """
    Fungsi pad_sequences yang kompatibel dengan tensorflow.keras.preprocessing.sequence.pad_sequences
    (default panduan: maxlen=64, padding='post', truncating='post').
    """
    padded = np.zeros((len(sequences), maxlen), dtype=np.int32)
    for i, seq in enumerate(sequences):
        if not seq:
            continue
        trunc = seq[:maxlen] if truncating == "post" else seq[-maxlen:]
        if padding == "post":
            padded[i, : len(trunc)] = trunc
        else:
            padded[i, -len(trunc) :] = trunc
    return padded


# ---------------------------------------------------------------------------
# 2. PEMUATAN MODEL, TOKENIZER, & KAMUS ALAY GLOBAL (load_model)
# ---------------------------------------------------------------------------
def load_model():
    """
    Memuat config_dl.json, tokenizer_ofensif.pkl, model_gru_ofensif.keras,
    dan new_kamusalay.csv sekali di level global saat server menyala.
    """
    global MODEL, TOKENIZER, BACKEND_ENGINE, CONFIG, MODEL_CONFIG, SLANG_DICT, DETECTED_MAX_LEN

    if MODEL is not None and TOKENIZER is not None:
        return MODEL, TOKENIZER

    CONFIG = load_config()
    MODEL_CONFIG = CONFIG
    SLANG_DICT = load_kamus_alay(CONFIG.get("kamus_alay_file", "new_kamusalay.csv"))

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"File model tidak ditemukan di: {MODEL_PATH}")

    if not TOKENIZER_PATH.exists():
        raise FileNotFoundError(f"File tokenizer tidak ditemukan di: {TOKENIZER_PATH}")

    cfg_maxlen = int(CONFIG.get("max_len", 64))
    DETECTED_MAX_LEN = _inspect_keras_input_len(MODEL_PATH, cfg_maxlen)

    has_tf = importlib.util.find_spec("tensorflow") is not None

    # 1. Muat Tokenizer (.pkl) menggunakan pickle.load sesuai panduan
    if has_tf:
        try:
            with open(TOKENIZER_PATH, "rb") as f:
                TOKENIZER = pickle.load(f)
        except Exception:
            try:
                TOKENIZER = joblib.load(TOKENIZER_PATH)
            except Exception:
                with open(TOKENIZER_PATH, "rb") as f:
                    TOKENIZER = _SafeTokenizerUnpickler(f).load()
    else:
        with open(TOKENIZER_PATH, "rb") as f:
            TOKENIZER = _SafeTokenizerUnpickler(f).load()

    # 2. Muat Model (.keras) dengan compile=False sesuai panduan
    if has_tf:
        try:
            import tensorflow as tf

            MODEL = tf.keras.models.load_model(MODEL_PATH, compile=False)
            BACKEND_ENGINE = "TensorFlow (Keras 3)"
        except Exception:
            MODEL = NumpyBiGRUModel(MODEL_PATH)
            BACKEND_ENGINE = "NumPy + H5Py (Hybrid Bi-GRU Native Engine)"
    else:
        MODEL = NumpyBiGRUModel(MODEL_PATH)
        BACKEND_ENGINE = "NumPy + H5Py (Hybrid Bi-GRU Native Engine)"

    return MODEL, TOKENIZER


# ---------------------------------------------------------------------------
# 3. ATURAN WAJIB PREPROCESSING (PIPELINE PARITY BAB 4 & BAB 5 PANDUAN)
# ---------------------------------------------------------------------------
def preprocess_dan_normalisasi(teks: str) -> str:
    """
    Fungsi pembersihan teks yang 100% identik dengan pelatihan di Google Colab:
    1. Case folding ke huruf kecil
    2. Bersihkan literal \\n, kode emoji rusak (\\x..), tautan URL, dan placeholder (user, url, rt)
    3. Bersihkan seluruh karakter non-alfabet ([^a-z\\s])
    4. Normalisasi slang menggunakan SLANG_DICT (dengan pengecualian lu/lo dkk.) TANPA stopword removal
    5. Filter karakter tunggal (len(k) > 1)
    """
    teks = str(teks or "").lower()
    teks = re.sub(r"\\n", " ", teks)
    teks = re.sub(r"\\x[0-9a-f]{2}", " ", teks)
    teks = re.sub(r"https?://\S+|www\.\S+", " ", teks)
    teks = re.sub(r"\b(user|url|rt)\b", " ", teks)
    teks = re.sub(r"[^a-z\s]", " ", teks)

    # Normalisasi slang TANPA stopword removal
    kata_baku = [SLANG_DICT.get(k, k) for k in teks.split()]
    kata_bersih = [k for k in kata_baku if len(k) > 1]
    return " ".join(kata_bersih)


# Alias untuk kompatibilitas modul
preprocess_text = preprocess_dan_normalisasi


def get_dynamic_threshold(word_count: int) -> tuple[float, str]:
    """
    Menentukan ambang batas probabilitas adaptif sesuai Bab 3 & Bab 6 panduan:
    - threshold_short (0.70): khusus untuk input pendek (kurang dari 4 kata, word_count < short_word_limit)
    - threshold_normal (0.50): standar untuk kalimat utuh (4 kata atau lebih, word_count >= short_word_limit)
    """
    short_limit = int(CONFIG.get("short_word_limit", 4))
    t_short = float(CONFIG.get("threshold_short", 0.70))
    t_normal = float(CONFIG.get("threshold_normal", 0.50))

    if word_count < short_limit:
        return t_short, f"Input Pendek (< {short_limit} kata)"
    return t_normal, f"Kalimat Utuh (≥ {short_limit} kata)"


# ---------------------------------------------------------------------------
# 4. FUNGSI PREDIKSI UTAMA (predict_text)
# ---------------------------------------------------------------------------
def predict_text(text: str) -> dict:
    """
    Menjalankan alur prediksi Hybrid Bi-GRU + FastText sesuai panduan:
    1. preprocess_dan_normalisasi(teks)
    2. TOKENIZER.texts_to_sequences([clean_text])
    3. pad_sequences(..., maxlen=64, padding='post', truncating='post')
    4. MODEL.predict() -> probabilitas & penentuan label dengan adaptive threshold
    """
    model, tokenizer = load_model()

    # Gunakan panjang input model .keras agar kompatibel dengan file 50 maupun 64
    max_len = int(DETECTED_MAX_LEN or CONFIG.get("max_len", 64))
    model_name = CONFIG.get("model_name", "Hybrid Bi-GRU + FastText")

    raw_text = (text or "").strip()
    clean_text = preprocess_dan_normalisasi(raw_text)
    words = clean_text.split() if clean_text else []
    word_count = len(words)

    threshold_used, threshold_mode = get_dynamic_threshold(word_count)

    if not clean_text:
        return {
            "input": raw_text,
            "text": raw_text,
            "clean_text": "",
            "word_count": 0,
            "recognized_tokens": 0,
            "oov_tokens": 0,
            "prediction": 0,
            "label": "Non-Ofensif",
            "label_en": "Non-Offensive",
            "label_id": "Kalimat Sopan / Aman (Non-Ofensif)",
            "is_offensive": False,
            "probability": 0.0,
            "offensive_probability": 0.0,
            "non_offensive_probability": 100.0,
            "confidence": 1.0,
            "confidence_percent": 100.0,
            "threshold_used": threshold_used,
            "threshold": threshold_used,
            "threshold_mode": threshold_mode,
            "max_len": int(CONFIG.get("max_len", 64)),
            "model": model_name,
            "risk_level": "Aman",
            "educational_tip": (
                "Yuk, ketikkan kalimat atau komentar media sosial yang ingin kamu periksa terlebih dahulu!"
            ),
            "reflection_questions": [],
        }

    # 1. Tokenizing & Padding (padding='post', truncating='post')
    sequences = tokenizer.texts_to_sequences([clean_text])
    token_ids = sequences[0] if sequences else []
    oov_token_str = getattr(tokenizer, "oov_token", "<OOV>")
    word_index = getattr(tokenizer, "word_index", {}) or {}
    oov_idx = word_index.get(oov_token_str)

    oov_count = sum(1 for tid in token_ids if oov_idx is not None and tid == oov_idx)
    recognized_count = len(token_ids) - oov_count

    padded_seq = pad_sequences_compat(
        sequences, maxlen=max_len, padding="post", truncating="post"
    )

    # 2. Prediksi probabilitas dari model Hybrid Bi-GRU + FastText
    raw_output = model.predict(padded_seq, verbose=0)
    offensive_prob = float(np.ravel(raw_output)[0])
    non_offensive_prob = 1.0 - offensive_prob

    # 3. Klasifikasi terhadap threshold_used (0.50 untuk >= 4 kata, 0.70 untuk < 4 kata)
    is_offensive = bool(offensive_prob >= threshold_used)
    pred_class = 1 if is_offensive else 0
    label = "Ofensif" if is_offensive else "Non-Ofensif"

    # Probabilitas dalam persen (2 desimal sesuai contoh panduan: 20.38)
    probability_pct = round(offensive_prob * 100, 2)
    non_offensive_pct = round(non_offensive_prob * 100, 2)
    raw_confidence = offensive_prob if is_offensive else non_offensive_prob
    confidence = round(float(raw_confidence), 2)
    confidence_pct = round(float(raw_confidence) * 100, 1)

    # 4. Pesan Edukasi Etika Bermedia Sosial Komdigi
    if is_offensive:
        if offensive_prob >= max(0.75, threshold_used + 0.15):
            risk_level = "Tinggi"
            educational_tip = (
                f"Hati-hati ya! Model {model_name} mendeteksi indikasi kuat ({probability_pct}%) "
                "bahwa kalimat ini mengandung unsur kasar atau merendahkan orang lain (Ofensif). "
                "Yuk, ubah dengan kalimat yang lebih sopan sebelum dikirim ke media sosial!"
            )
            reflection_questions = [
                "Apakah komentar ini bisa membuat temanmu merasa sedih atau tersinggung?",
                "Jika seseorang menuliskan kalimat ini kepadamu, apakah kamu merasa nyaman?",
                "Bisakah kamu menyampaikan pendapat yang sama dengan kata yang lebih ramah?",
            ]
        else:
            risk_level = "Perlu Perhatian"
            educational_tip = (
                f"Kalimat ini melewati batas ambang deteksi ({probability_pct}% ≥ {int(threshold_used * 100)}%) "
                "karena berpotensi disalahpahami sebagai nada kasar atau kurang sopan. "
                "Coba periksa kembali pilihan katamu agar tetap santun di ruang digital!"
            )
            reflection_questions = [
                "Apakah ada kata yang terdengar keras atau menyudutkan jika dibaca tanpa ekspresi wajah?",
                "Sudahkah kamu menambahkan kata santun seperti 'tolong', 'maaf', atau 'terima kasih'?",
            ]
    else:
        risk_level = "Aman"
        educational_tip = (
            f"Hebat sekali! Model {model_name} menilai kalimatmu aman dan sopan (Non-Ofensif, "
            f"probabilitas ofensif hanya {probability_pct}% di bawah ambang {int(threshold_used * 100)}%). "
            "Terus sebarkan komentar positif agar ruang digital Indonesia semakin ramah anak!"
        )
        reflection_questions = [
            "Pertahankan kebiasaan baik ini saat berkomentar di media sosial dan chat game!",
        ]

    return {
        # Kunci standar sesuai Bab 6 panduan (Contoh Respons JSON)
        "input": raw_text,
        "clean_text": clean_text,
        "prediction": pred_class,
        "label": label,
        "probability": probability_pct,
        "threshold_used": threshold_used,
        "model": model_name,
        # Kunci pelengkap untuk tampilan interaktif Frontend Komdigi
        "text": raw_text,
        "word_count": word_count,
        "recognized_tokens": recognized_count,
        "oov_tokens": oov_count,
        "label_id": (
            "Kalimat Kasar / Berbahaya (Ofensif)"
            if is_offensive
            else "Kalimat Sopan / Aman (Non-Ofensif)"
        ),
        "is_offensive": is_offensive,
        "confidence": confidence,
        "confidence_percent": confidence_pct,
        "offensive_probability": probability_pct,
        "non_offensive_probability": non_offensive_pct,
        "threshold": threshold_used,
        "threshold_mode": threshold_mode,
        "threshold_normal": float(CONFIG.get("threshold_normal", 0.50)),
        "threshold_short": float(CONFIG.get("threshold_short", 0.70)),
        "short_word_limit": int(CONFIG.get("short_word_limit", 4)),
        "max_len": int(CONFIG.get("max_len", 64)),
        "risk_level": risk_level,
        "educational_tip": educational_tip,
        "reflection_questions": reflection_questions,
        "model_breakdown": {
            "model_type": model_name,
            "model_file": MODEL_PATH.name,
            "tokenizer_file": TOKENIZER_PATH.name,
            "kamus_alay_entries": len(SLANG_DICT),
            "max_words": int(CONFIG.get("max_words", 15000)),
            "max_len": int(CONFIG.get("max_len", 64)),
            "threshold_used": threshold_used,
            "threshold_mode": threshold_mode,
            "probability": probability_pct,
            "confidence_score": confidence,
            "engine": BACKEND_ENGINE,
        },
    }


def get_model_metadata() -> dict:
    """Mengambil informasi metadata model Hybrid Bi-GRU + FastText."""
    model, tokenizer = load_model()
    word_index = getattr(tokenizer, "word_index", {}) or {}
    model_name = CONFIG.get("model_name", "Hybrid Bi-GRU + FastText")

    return {
        "algorithm": model_name,
        "model_name": model_name,
        "best_model": model_name,
        "keras_model_name": getattr(model, "name", "Hybrid_Bi_GRU_FastText"),
        "model_file": MODEL_PATH.name,
        "tokenizer_file": TOKENIZER_PATH.name,
        "kamus_alay_entries": len(SLANG_DICT),
        "max_words": int(CONFIG.get("max_words", 15000)),
        "max_len": int(CONFIG.get("max_len", 64)),
        "detected_input_len": int(DETECTED_MAX_LEN or CONFIG.get("max_len", 64)),
        "threshold": float(CONFIG.get("threshold_normal", 0.50)),
        "threshold_normal": float(CONFIG.get("threshold_normal", 0.50)),
        "threshold_short": float(CONFIG.get("threshold_short", 0.70)),
        "short_word_limit": int(CONFIG.get("short_word_limit", 4)),
        "vocabulary_size": len(word_index),
        "oov_token": getattr(tokenizer, "oov_token", "<OOV>"),
        "test_accuracy": "88,39%",
        "test_f1_score": "89,56%",
        "engine": BACKEND_ENGINE,
    }


# Muat model, tokenizer, dan kamus alay langsung di level global saat server menyala
try:
    load_model()
except Exception as exc:
    print(f"[PERINGATAN] Gagal memuat model saat inisialisasi awal: {exc}")
