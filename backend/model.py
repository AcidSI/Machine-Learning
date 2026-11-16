"""
Modul Machine Learning (TF-IDF + Logistic Regression & Naive Bayes)
untuk Deteksi Kalimat Offensive Bahasa Indonesia.
"""

import os
import re
from datetime import datetime
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from dataset import (
    TRAINING_DATA,
    OFFENSIVE_LEXICON,
    LITERAL_ANIMAL_CONTEXT_WORDS,
    LITERAL_NEUTRAL_CONTEXT_WORDS,
)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "offensive_model.pkl")

# Normalisasi singkatan / variasi ejaan slang Bahasa Indonesia
SLANG_NORMALIZATION = {
    "gblg": "goblok",
    "gblk": "goblok",
    "tlol": "tolol",
    "tll": "tolol",
    "bgo": "bego",
    "bgst": "bangsat",
    "bngst": "bangsat",
    "bangsad": "bangsat",
    "anjg": "anjing",
    "anjrit": "anjir",
    "anjay": "anjir",
    "kmprt": "kampret",
    "bct": "bacot",
    "cot": "bacot",
    "gk": "tidak",
    "ga": "tidak",
    "nggak": "tidak",
    "gak": "tidak",
    "kagak": "tidak",
    "bgt": "banget",
    "yg": "yang",
    "elo": "lo",
    "lu": "lo",
    "gw": "gue",
    "gua": "gue",
    "org": "orang",
    "dgn": "dengan",
    "krn": "karena",
    "utk": "untuk",
    "jd": "jadi",
    "udh": "sudah",
    "sdh": "sudah",
    "blm": "belum",
    "tp": "tapi",
    "jgn": "jangan",
    "sm": "sama",
    "dr": "dari",
    "aja": "saja",
}

LEET_MAP = str.maketrans({
    "0": "o",
    "1": "i",
    "3": "e",
    "4": "a",
    "5": "s",
    "7": "t",
    "@": "a",
    "$": "s",
})


def preprocess_text(text: str) -> str:
    """Membersihkan dan menormalisasi teks Bahasa Indonesia untuk model ML."""
    if not text:
        return ""
    cleaned = text.lower().strip()
    # Normalisasi angka leet di dalam huruf (contoh: b0d0h -> bodoh)
    cleaned = re.sub(
        r"\b(?=[a-z0-9@$]*[a-z])[a-z0-9@$]+\b",
        lambda m: m.group(0).translate(LEET_MAP),
        cleaned,
    )
    # Hapus pengulangan karakter berlebih (contoh: bodooooh -> bodoh)
    cleaned = re.sub(r"(.)\1{2,}", r"\1", cleaned)
    # Hapus tanda baca selain spasi
    cleaned = re.sub(r"[^a-z\s]", " ", cleaned)
    tokens = [SLANG_NORMALIZATION.get(tok, tok) for tok in cleaned.split()]
    return " ".join(tokens)


class OffensiveLanguageDetector:
    """
    Kelas utama pendeteksi kalimat offensive berbasis Machine Learning
    (TF-IDF + Logistic Regression & Multinomial Naive Bayes)
    dilengkapi analisis edukatif ramah anak.
    """

    def __init__(self):
        self.pipeline = None
        self.nb_pipeline = None
        self.metrics = {}
        self.custom_samples = []
        self._load_or_train()

    def _load_or_train(self):
        if os.path.exists(MODEL_PATH):
            try:
                saved = joblib.load(MODEL_PATH)
                self.pipeline = saved["pipeline"]
                self.nb_pipeline = saved.get("nb_pipeline")
                self.metrics = saved.get("metrics", {})
                self.custom_samples = saved.get("custom_samples", [])
                return
            except Exception:
                pass
        self.train_model()

    def train_model(self):
        """Melatih pipeline TF-IDF + Logistic Regression dan Naive Bayes."""
        all_data = list(TRAINING_DATA) + list(self.custom_samples)
        raw_texts = [item[0] for item in all_data]
        labels = np.array([item[1] for item in all_data])
        processed_texts = [preprocess_text(t) for t in raw_texts]

        # Gabungan fitur kata (unigram-bigram) dan karakter (untuk menangkap variasi ketikan)
        features = FeatureUnion([
            (
                "word_tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=1,
                    sublinear_tf=True,
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
        ])

        self.pipeline = Pipeline([
            ("features", features),
            ("clf", LogisticRegression(C=2.5, max_iter=1000, random_state=42)),
        ])

        self.nb_pipeline = Pipeline([
            (
                "word_tfidf",
                TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True),
            ),
            ("clf", MultinomialNB(alpha=0.5)),
        ])

        # Evaluasi dengan 5-Fold Stratified Cross Validation
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_lr = cross_validate(
            self.pipeline,
            processed_texts,
            labels,
            cv=skf,
            scoring=["accuracy", "precision", "recall", "f1"],
        )
        cv_nb = cross_validate(
            self.nb_pipeline,
            processed_texts,
            labels,
            cv=skf,
            scoring=["accuracy", "precision", "recall", "f1"],
        )

        # Fit penuh pada seluruh data pelatihan
        self.pipeline.fit(processed_texts, labels)
        self.nb_pipeline.fit(processed_texts, labels)

        train_preds = self.pipeline.predict(processed_texts)
        cm = confusion_matrix(labels, train_preds).tolist()

        # Ambil kata-kata dengan bobot tertinggi pada model Naive Bayes / Word TF-IDF
        word_vec = self.pipeline.named_steps["features"].transformer_list[0][1]
        feature_names = word_vec.get_feature_names_out()
        n_word_features = len(feature_names)
        lr_coefs = self.pipeline.named_steps["clf"].coef_[0][:n_word_features]

        top_offensive_idx = np.argsort(lr_coefs)[-10:][::-1]
        top_polite_idx = np.argsort(lr_coefs)[:10]

        self.metrics = {
            "algorithm": "TF-IDF (Word + Char N-Gram) + Logistic Regression",
            "comparison_algorithm": "TF-IDF + Multinomial Naive Bayes",
            "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "dataset_size": len(all_data),
            "offensive_count": int(np.sum(labels == 1)),
            "non_offensive_count": int(np.sum(labels == 0)),
            "vocabulary_size": int(n_word_features),
            "cv_metrics": {
                "logistic_regression": {
                    "accuracy": round(float(np.mean(cv_lr["test_accuracy"])) * 100, 2),
                    "precision": round(float(np.mean(cv_lr["test_precision"])) * 100, 2),
                    "recall": round(float(np.mean(cv_lr["test_recall"])) * 100, 2),
                    "f1_score": round(float(np.mean(cv_lr["test_f1"])) * 100, 2),
                },
                "naive_bayes": {
                    "accuracy": round(float(np.mean(cv_nb["test_accuracy"])) * 100, 2),
                    "precision": round(float(np.mean(cv_nb["test_precision"])) * 100, 2),
                    "recall": round(float(np.mean(cv_nb["test_recall"])) * 100, 2),
                    "f1_score": round(float(np.mean(cv_nb["test_f1"])) * 100, 2),
                },
            },
            "train_accuracy": round(float(accuracy_score(labels, train_preds)) * 100, 2),
            "confusion_matrix": cm,
            "top_offensive_features": [
                {"term": str(feature_names[i]), "weight": round(float(lr_coefs[i]), 3)}
                for i in top_offensive_idx
            ],
            "top_polite_features": [
                {"term": str(feature_names[i]), "weight": round(float(lr_coefs[i]), 3)}
                for i in top_polite_idx
            ],
        }

        joblib.dump(
            {
                "pipeline": self.pipeline,
                "nb_pipeline": self.nb_pipeline,
                "metrics": self.metrics,
                "custom_samples": self.custom_samples,
            },
            MODEL_PATH,
        )
        return self.metrics

    def add_training_sample(self, text: str, label: int, category: str = "Tambahan Pengguna"):
        """Menambahkan contoh kalimat baru dan melatih ulang model."""
        self.custom_samples.append((text.strip(), int(label), category))
        return self.train_model()

    def _is_literal_animal_context(self, normalized_text: str) -> bool:
        """Memeriksa apakah penyebutan hewan berada dalam konteks harfiah (bukan umpatan)."""
        insult_markers = {"dasar", "lo", "lu", "gue", "kau", "muka", "mirip", "kayak", "bangsat", "bodoh", "tolol"}
        tokens = set(normalized_text.split())
        if tokens.intersection(insult_markers):
            return False
        for ctx in LITERAL_ANIMAL_CONTEXT_WORDS:
            if ctx in normalized_text:
                return True
        return False

    def _is_literal_neutral_context(self, normalized_text: str) -> bool:
        for ctx in LITERAL_NEUTRAL_CONTEXT_WORDS:
            if ctx in normalized_text:
                return True
        return False

    def _generate_polite_suggestion(self, original_text: str, detected_words: list) -> str:
        """Menghasilkan saran kalimat sopan pengganti untuk edukasi anak."""
        if not detected_words:
            return original_text

        rewritten = original_text
        # Hapus kata pemicu makian seperti "Dasar ", "Woi ", "Heh "
        rewritten = re.sub(r"\b(dasar|woi|heh)\s+", "", rewritten, flags=re.IGNORECASE)
        for item in detected_words:
            pattern = re.compile(re.escape(item["word"]), re.IGNORECASE)
            rewritten = pattern.sub(item["polite_replacement"], rewritten)

        # Ganti kata ganti kasar lo/gue menjadi kamu/saya
        rewritten = re.sub(r"\b(lo|lu|kau)\b", "kamu", rewritten, flags=re.IGNORECASE)
        rewritten = re.sub(r"\b(gue|gua)\b", "saya", rewritten, flags=re.IGNORECASE)
        rewritten = re.sub(r"!+", ".", rewritten).strip()

        if rewritten:
            rewritten = rewritten[0].upper() + rewritten[1:]
        return (
            f"{rewritten} (Atau gunakan kalimat santun: "
            f"'Teman, mari kita bicarakan dan perbaiki ini bersama-sama dengan baik ya.')"
        )

    def predict(self, text: str) -> dict:
        """
        Memprediksi apakah kalimat mengandung unsur offensive atau non-offensive,
        disertai analisis kata, saran perbaikan, dan penjelasan edukatif.
        """
        raw_text = (text or "").strip()
        if not raw_text:
            return {
                "error": "Kalimat tidak boleh kosong.",
                "is_offensive": False,
            }

        normalized = preprocess_text(raw_text)
        tokens = normalized.split()

        # 1. Prediksi probabilitas dari kedua model ML
        lr_proba = float(self.pipeline.predict_proba([normalized])[0][1])
        nb_proba = float(self.nb_pipeline.predict_proba([normalized])[0][1])

        # 2. Deteksi leksikon & konteks kalimat
        literal_animal = self._is_literal_animal_context(normalized)
        literal_neutral = self._is_literal_neutral_context(normalized)

        detected_words = []
        for phrase, info in OFFENSIVE_LEXICON.items():
            # Cek kecocokan kata/frasa utuh
            if re.search(rf"\b{re.escape(phrase)}\b", normalized):
                if info.get("literal_animal") and literal_animal:
                    continue
                if info.get("contextual_insult") and literal_neutral:
                    continue
                detected_words.append({
                    "word": phrase,
                    "category": info["category"],
                    "severity": info["severity"],
                    "polite_replacement": info["polite_replacement"],
                    "explanation": info["explanation"],
                })

        # 3. Gabungkan skor ML dengan temuan leksikon kontekstual
        if literal_animal and not detected_words:
            final_prob = min(lr_proba * 0.45, 0.30)
        elif detected_words:
            max_sev_boost = 0.45 if any(w["severity"] == "Tinggi" for w in detected_words) else 0.32
            final_prob = min(0.99, max(lr_proba, 0.55) + max_sev_boost * 0.65)
        else:
            final_prob = (lr_proba * 0.7) + (nb_proba * 0.3)

        is_offensive = bool(final_prob >= 0.50 or len(detected_words) > 0)

        # Tentukan tingkat keparahan (severity) & kategori utama
        if not is_offensive:
            severity = "Aman"
            category = "Kalimat Positif & Santun"
            if literal_animal:
                category = "Kalimat Netral (Konteks Hewan)"
        else:
            if any(w["severity"] == "Tinggi" for w in detected_words) or final_prob >= 0.82:
                severity = "Tinggi"
            elif any(w["severity"] == "Sedang" for w in detected_words) or final_prob >= 0.65:
                severity = "Sedang"
            else:
                severity = "Ringan"

            if detected_words:
                category = detected_words[0]["category"]
            else:
                category = "Nada Kalimat Kurang Sopan / Merendahkan"

        # 4. Pesan edukasi ramah anak
        if is_offensive:
            if detected_words:
                word_list_str = ", ".join(f"'{w['word']}'" for w in detected_words)
                educational_message = (
                    f"Kalimat ini terdeteksi mengandung kata yang kurang pantas ({word_list_str}). "
                    f"{detected_words[0]['explanation']} Yuk, ganti dengan kalimat yang lebih ramah!"
                )
            else:
                educational_message = (
                    "Model AI mendeteksi pola kalimat yang bernada menyudutkan atau kurang sopan. "
                    "Mari sampaikan pendapat dengan bahasa yang menghargai perasaan teman!"
                )
            polite_suggestion = self._generate_polite_suggestion(raw_text, detected_words)
        else:
            educational_message = (
                "Hebat sekali! Kalimat yang kamu gunakan sudah sopan, ramah, dan aman. "
                "Terus pertahankan kebiasaan berbicara santun kepada teman, guru, dan keluarga ya!"
            )
            polite_suggestion = raw_text

        confidence_pct = round(
            (final_prob if is_offensive else (1.0 - final_prob)) * 100, 1
        )
        offensive_score_pct = round(final_prob * 100, 1)

        return {
            "text": raw_text,
            "preprocessed_text": normalized,
            "word_count": len(tokens),
            "label": "offensive" if is_offensive else "non-offensive",
            "label_id": "Kalimat Kasar / Berbahaya (Offensive)" if is_offensive else "Kalimat Sopan / Aman (Non-Offensive)",
            "is_offensive": is_offensive,
            "offensive_probability": offensive_score_pct,
            "confidence": confidence_pct,
            "severity": severity,
            "category": category,
            "detected_words": detected_words,
            "polite_suggestion": polite_suggestion,
            "educational_message": educational_message,
            "model_breakdown": {
                "logistic_regression_score": round(lr_proba * 100, 1),
                "naive_bayes_score": round(nb_proba * 100, 1),
                "hybrid_final_score": offensive_score_pct,
            },
        }


# Singleton instance yang siap digunakan oleh Flask server
detector = OffensiveLanguageDetector()
