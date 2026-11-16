# SapaSantun AI — Aplikasi Web Edukasi & Deteksi Kalimat Offensive

**SapaSantun AI** adalah aplikasi web *full-stack* interaktif untuk mendeteksi apakah sebuah kalimat dalam Bahasa Indonesia mengandung unsur **offensive** (kata kasar, makian, perundungan/*cyberbullying*, *body shaming*, atau ancaman) atau **non-offensive** (kalimat sopan, ramah, dan membangun).

Website ini dirancang khusus sebagai media **edukasi masyarakat dan anak-anak** guna mencegah dampak buruk penggunaan bahasa kasar sejak dini, baik di lingkungan sekolah, rumah, maupun ruang digital.

---

## 1. Struktur Direktori Proyek

Sesuai ketentuan arsitektur proyek, *root* direktori hanya memiliki dua folder utama (`frontend/` dan `backend/`), sementara seluruh file konfigurasi dan *package manager* berada di *root* direktori:

```text
├── frontend/                  # Kode antarmuka pengguna (React + Vite + Tailwind CSS)
│   ├── src/
│   │   ├── utils/
│   │   │   └── localFallback.js # Data edukasi default & fallback analisis lokal
│   │   ├── App.jsx            # Komponen utama UI (Deteksi AI, Edukasi, Kuis, Lab ML)
│   │   ├── index.css          # Konfigurasi stylesheet Tailwind CSS
│   │   └── main.jsx           # Entry point aplikasi React
│   └── index.html             # Template HTML utama
├── backend/                   # Kode API server & model ML (Python Flask + Scikit-Learn)
│   ├── app.py                 # Server REST API Flask
│   ├── model.py               # Pipeline ML (TF-IDF + Logistic Regression & Naive Bayes)
│   └── dataset.py             # Dataset Bahasa Indonesia, leksikon, & materi edukasi anak
├── package.json               # Dependencies & scripts frontend (di luar folder frontend)
├── vite.config.js             # Konfigurasi bundler Vite (mengarahkan root ke frontend/)
├── tailwind.config.js         # Konfigurasi Tailwind CSS
├── postcss.config.js          # Konfigurasi PostCSS
├── requirements.txt           # Dependencies Python backend (di luar folder backend)
├── .gitignore                 # Daftar file/folder yang diabaikan Git
└── README.md                  # Panduan lengkap menjalankan proyek
```

---

## 2. Fitur Utama

1. **Deteksi Kalimat AI Real-Time (`Offensive` vs `Non-Offensive`)**
   - Menganalisis kalimat menggunakan gabungan model Machine Learning (**TF-IDF Word/Char N-Gram + Logistic Regression & Multinomial Naive Bayes**) serta analisis konteks Bahasa Indonesia.
   - **Peka Konteks (Contextual Disambiguation)**: Membedakan kata nama hewan dalam kalimat harfiah/netral (mis. *"Kemarin saya melihat anjing pelacak yang pintar di taman"* -> **Non-Offensive**) dari penggunaan sebagai umpatan kasar (*"Dasar anjing lo..."* -> **Offensive**).
   - **Highlight Kata Kasar & Penjelasan Ramah Anak**: Menandai kata yang tidak pantas disertai penjelasan mengapa kata tersebut menyakiti perasaan teman.
   - **Saran Perbaikan Kalimat Santun Otomatis**: Memberikan rekomendasi kalimat pengganti yang lebih sopan dan tombol sekali klik untuk menerapkannya.
2. **Zona Edukasi Anak & Kamus Kata Sopan**
   - Penjelasan visual mengenai 4 dampak buruk bahasa kasar (Psikologis, Persahabatan, Jejak Digital, dan Empati).
   - Tabel perbandingan situasi nyata (*"Jangan Katakan Ini"* vs *"Katakan Ini"*).
   - **Kamus Kata Pengganti Sopan** dilengkapi fitur pencarian dan filter tingkat bahaya.
3. **Kuis Anak Hebat (Interaktif)**
   - Simulasi kasus nyata di sekolah, permainan *online*, dan media sosial untuk melatih empati anak memilih kalimat yang santun.
4. **Laboratorium Model Machine Learning**
   - Menampilkan metrik evaluasi *5-Fold Stratified Cross Validation* (Accuracy, Precision, Recall, F1-Score) antara **Logistic Regression** dan **Multinomial Naive Bayes**.
   - Menampilkan bobot fitur kata (*Top Offensive & Polite Features*).
   - Fitur **Retrain Model Langsung**: Guru/orang tua dapat menambahkan contoh kalimat baru dan melatih ulang model ML secara instan melalui antarmuka web.

---

## 3. Cara Menjalankan Proyek

### Prasyarat
- **Python** 3.9+
- **Node.js** 18+ dan **npm**

---

### Langkah A: Menjalankan Backend (Python Flask + Scikit-Learn)

Buka terminal pada *root* direktori proyek:

```bash
# 1. Buat virtual environment Python (opsional namun disarankan)
python -m venv .venv

# 2. Aktifkan virtual environment
# Untuk Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Untuk Windows CMD:
.\.venv\Scripts\activate.bat
# Untuk macOS / Linux:
source .venv/bin/activate

# 3. Install dependencies backend dari root direktori
pip install -r requirements.txt

# 4. Jalankan server Flask
python backend/app.py
```

Server Flask akan otomatis melatih model Machine Learning (dan menyimpan file `backend/offensive_model.pkl`) lalu berjalan di:
- **URL Backend API**: `http://127.0.0.1:5000`

---

### Langkah B: Menjalankan Frontend (React + Vite + Tailwind CSS)

Buka terminal baru pada *root* direktori proyek:

```bash
# 1. Install dependencies frontend dari root direktori
npm install

# 2. Jalankan server development Vite
npm run dev
```

Buka browser dan kunjungi:
- **URL Aplikasi Web**: `http://localhost:5173`

---

## 4. Dokumentasi Endpoint REST API Backend

| Method | Endpoint | Deskripsi |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Memeriksa status server Flask dan kesiapan model Machine Learning. |
| `POST` | `/api/predict` | Menganalisis satu kalimat (`{ "text": "..." }`) dan mengembalikan label, probabilitas, kata kasar terdeteksi, serta saran kalimat sopan. |
| `POST` | `/api/predict-batch` | Menganalisis beberapa kalimat sekaligus (`{ "texts": ["...", "..."] }`). |
| `GET` | `/api/education` | Mengambil materi edukasi dampak bahasa kasar, kamus kata sopan, dan soal kuis. |
| `GET` | `/api/model-info` | Mengambil metrik evaluasi model ML (Accuracy, Precision, Recall, F1-Score) dan fitur kata teratas. |
| `POST` | `/api/train-sample` | Menambahkan sampel kalimat baru (`{ "text": "...", "label": 0\|1 }`) dan melatih ulang model ML. |

### Contoh Request `POST /api/predict`

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Dasar bodoh kamu, begitu saja tidak becus!"}'
```
