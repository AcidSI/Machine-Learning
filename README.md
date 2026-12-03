# KOMDIGI Sahabat Tunas Digital — Deteksi Kalimat Ofensif AI

Aplikasi web *full-stack* interaktif bertema **Kementerian Komunikasi dan Digital Republik Indonesia (Komdigi)** untuk mendeteksi apakah sebuah kalimat atau komentar media sosial berbahasa Indonesia mengandung unsur **Ofensif** (bahasa kasar, umpatan, perundungan siber/*cyberbullying*) atau **Non-Ofensif** (kalimat sopan dan aman).

Aplikasi ini dirancang sebagai media edukasi **etika bermedia sosial ramah anak** guna mencegah dampak buruk penggunaan bahasa kasar sejak dini.

---

## 1. Struktur Direktori Proyek

Pada *root* direktori hanya terdapat dua folder utama (`frontend/` dan `backend/`), sementara file konfigurasi dan *package manager* berada di *root*:

```text
├── frontend/                       # Antarmuka pengguna (React + Vite + Tailwind CSS)
│   ├── src/
│   │   ├── utils/
│   │   │   └── localFallback.js    # Contoh kalimat uji & fallback simulasi lokal
│   │   ├── App.jsx                 # UI utama Komdigi (Deteksi Kalimat AI)
│   │   ├── index.css               # Stylesheet Tailwind CSS
│   │   └── main.jsx                # Entry point React
│   └── index.html                  # Template HTML utama
├── backend/                        # API server Flask & inferensi model Deep Learning
│   ├── models/                     # 4 artefak utama model
│   │   ├── model_gru_ofensif.keras # Model Hybrid_BiGRU_FastText (Bi-GRU + Conv1D + FastText)
│   │   ├── tokenizer_ofensif.pkl   # Keras Tokenizer (max_words = 15.000, <OOV>)
│   │   ├── config_dl.json          # Parameter inferensi (max_len=64, adaptive threshold)
│   │   └── new_kamusalay.csv       # Kamus normalisasi slang Bahasa Indonesia (latin-1)
│   ├── app.py                      # Server REST API Flask
│   ├── model_handler.py            # Loader model, preprocessing parity, & fungsi prediksi
│   └── model.py                    # Alias kompatibilitas ke model_handler.py
├── package.json                    # Dependencies & scripts frontend
├── vite.config.js                  # Konfigurasi Vite (root: frontend/)
├── tailwind.config.js              # Konfigurasi Tailwind CSS
├── postcss.config.js               # Konfigurasi PostCSS
├── requirements.txt                # Dependencies Python backend
├── .gitignore                      # Daftar file/folder yang diabaikan Git
└── README.md                       # Panduan proyek
```

---

## 2. Arsitektur Model & Pipeline Inferensi

- **Model**: `Hybrid_BiGRU_FastText` ([backend/models/model_gru_ofensif.keras](backend/models/model_gru_ofensif.keras))
  - `InputLayer (64)` → `Embedding (15000, 300)` (FastText) → `SpatialDropout1D (0.35)`
  - `Bidirectional(GRU(64))` (`128` fitur) → `Conv1D (filters=64, kernel_size=3, padding='same', ReLU)`
  - `Concatenate(GlobalMaxPooling1D, GlobalAveragePooling1D)` (`128`) → `Dense(32, ReLU)` → `Dense(1, Sigmoid)`
- **Preprocessing Parity (`preprocess_dan_normalisasi`)**:
  - Case folding ke huruf kecil, pembersihan `\n`, `\x..`, URL, placeholder (`user`, `url`, `rt`), dan non-alfabet (`[^a-z\s]`).
  - Normalisasi slang menggunakan `new_kamusalay.csv` (`encoding="latin-1"`, `header=None`) dengan pengecualian kata ganti informal `['lu', 'lo', 'elu', 'loe', 'elo', 'luu', 'loo']`.
  - **Tanpa stopword removal** dan membuang token 1 huruf (`len(k) > 1`).
  - *Padding* ke `max_len = 64` (`padding="post"`, `truncating="post"`).
- **Adaptive Threshold (`config_dl.json`)**:
  - **Kalimat Utuh (`≥ 4` kata)**: `threshold_normal = 0.55`
  - **Input Pendek (`< 4` kata)**: `threshold_short = 0.82`
- **Kompatibilitas Engine**: Otomatis memakai **TensorFlow / Keras 3** jika terpasang, atau beralih ke **NumPy + H5Py Native Engine** (membaca bobot asli `model.weights.h5`) agar tetap berjalan lancar di Python 3.13/3.14 Windows.

---

## 3. Cara Menjalankan Proyek

Buka **2 terminal terpisah** di *root* direktori proyek:

### Terminal 1 — Backend (Python Flask)
```powershell
# 1. Buat virtual environment (cukup sekali di awal)
python -m venv .venv

# 2. Install dependencies Python
.\.venv\Scripts\pip install -r requirements.txt

# 3. Jalankan server Flask
.\.venv\Scripts\python backend/app.py
```
Server berjalan di `http://127.0.0.1:5000`.

### Terminal 2 — Frontend (React + Vite)
```powershell
# 1. Install dependencies Node.js (cukup sekali di awal)
npm install

# 2. Jalankan server Vite
npm run dev
```
Buka browser dan kunjungi **`http://localhost:5173`**.

---

## 4. Dokumentasi Endpoint REST API

| Method | Endpoint | Deskripsi |
| :--- | :--- | :--- |
| `GET` | `/health` atau `/api/health` | Status server Flask dan metadata model aktif (`config_dl.json`). |
| `POST` | `/predict` atau `/api/predict` | Prediksi kalimat (`{ "text": "..." }`, juga mendukung kunci `tweet` / `kalimat`). |
| `POST` | `/api/predict-batch` | Prediksi hingga 25 kalimat sekaligus (`{ "texts": ["...", "..."] }`). |
| `GET` | `/api/model-info` | Informasi lengkap arsitektur dan konfigurasi model. |
