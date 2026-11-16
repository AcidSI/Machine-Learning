import React, { useState, useEffect } from "react";
import {
  ShieldCheck,
  ShieldAlert,
  Sparkles,
  BookOpen,
  Award,
  Cpu,
  Send,
  RotateCcw,
  CheckCircle2,
  AlertTriangle,
  HeartHandshake,
  MessageSquareHeart,
  Lightbulb,
  Search,
  ArrowRight,
  RefreshCw,
  PlusCircle,
  History,
  HelpCircle,
  Smile,
  Frown,
} from "lucide-react";
import {
  PRESET_EXAMPLES,
  DEFAULT_EDUCATION_DATA,
  DEFAULT_MODEL_INFO,
  fallbackPredictClient,
} from "./utils/localFallback";

const API_BASE = import.meta.env.VITE_API_URL || "http://127.0.0.1:5000";

export default function App() {
  const [activeTab, setActiveTab] = useState("detector");
  const [backendOnline, setBackendOnline] = useState(false);

  // State Deteksi Kalimat
  const [inputText, setInputText] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);

  // State Edukasi & Kamus
  const [educationData, setEducationData] = useState(DEFAULT_EDUCATION_DATA);
  const [dictSearch, setDictSearch] = useState("");
  const [dictSeverity, setDictSeverity] = useState("Semua");

  // State Kuis Interaktif
  const [quizAnswers, setQuizAnswers] = useState({});
  const [quizSubmitted, setQuizSubmitted] = useState(false);

  // State Info Model ML & Tambah Sampel Latih
  const [modelInfo, setModelInfo] = useState(DEFAULT_MODEL_INFO);
  const [newSampleText, setNewSampleText] = useState("");
  const [newSampleLabel, setNewSampleLabel] = useState(0);
  const [newSampleCategory, setNewSampleCategory] = useState("Kalimat Sopan Anak");
  const [trainStatus, setTrainStatus] = useState("");
  const [isTraining, setIsTraining] = useState(false);

  // Cek koneksi backend & muat data awal
  useEffect(() => {
    checkBackendAndLoadData();
  }, []);

  async function checkBackendAndLoadData() {
    try {
      const healthRes = await fetch(`${API_BASE}/api/health`);
      if (healthRes.ok) {
        setBackendOnline(true);
        const [eduRes, mdlRes] = await Promise.all([
          fetch(`${API_BASE}/api/education`),
          fetch(`${API_BASE}/api/model-info`),
        ]);
        if (eduRes.ok) {
          const eduJson = await eduRes.json();
          if (eduJson.data) setEducationData(eduJson.data);
        }
        if (mdlRes.ok) {
          const mdlJson = await mdlRes.json();
          if (mdlJson.data) setModelInfo(mdlJson.data);
        }
      } else {
        setBackendOnline(false);
      }
    } catch {
      setBackendOnline(false);
    }
  }

  async function handleAnalyze(customText) {
    const targetText = (typeof customText === "string" ? customText : inputText).trim();
    if (!targetText) {
      setErrorMsg("Yuk, ketik atau pilih contoh kalimat terlebih dahulu untuk diperiksa!");
      return;
    }

    setErrorMsg("");
    setIsLoading(true);

    try {
      const response = await fetch(`${API_BASE}/api/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: targetText }),
      });

      if (!response.ok) {
        throw new Error("Gagal menghubungi server API");
      }

      const json = await response.json();
      setBackendOnline(true);
      setResult(json.data);
      setHistory((prev) => [json.data, ...prev.slice(0, 7)]);
    } catch {
      // Gunakan fallback analisis lokal jika server Flask belum menyala
      setBackendOnline(false);
      const localRes = fallbackPredictClient(targetText);
      setResult(localRes);
      setHistory((prev) => [localRes, ...prev.slice(0, 7)]);
    } finally {
      setIsLoading(false);
    }
  }

  function handlePresetClick(presetText) {
    setInputText(presetText);
    setActiveTab("detector");
    handleAnalyze(presetText);
  }

  function handleApplyPoliteSuggestion() {
    if (!result || !result.polite_suggestion) return;
    // Ambil bagian kalimat utama sebelum keterangan dalam kurung jika ada
    const cleanPolite = result.polite_suggestion.split(" (Atau gunakan")[0].trim();
    setInputText(cleanPolite);
    handleAnalyze(cleanPolite);
  }

  async function handleAddTrainingSample(e) {
    e.preventDefault();
    if (!newSampleText.trim()) return;
    setIsTraining(true);
    setTrainStatus("");

    try {
      const res = await fetch(`${API_BASE}/api/train-sample`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text: newSampleText.trim(),
          label: Number(newSampleLabel),
          category: newSampleCategory,
        }),
      });
      if (!res.ok) throw new Error("Server Flask belum aktif");
      const json = await res.json();
      setModelInfo((prev) => ({
        ...prev,
        metrics: json.data.metrics,
        custom_samples_count: (prev.custom_samples_count || 0) + 1,
      }));
      setNewSampleText("");
      setTrainStatus("Berhasil! Kalimat ditambahkan & model Machine Learning telah dilatih ulang.");
      setBackendOnline(true);
    } catch {
      setTrainStatus(
        "Pastikan server Flask (python backend/app.py) sedang berjalan untuk melatih ulang model."
      );
    } finally {
      setIsTraining(false);
    }
  }

  // Highlight kata kasar pada kalimat yang diuji
  function renderHighlightedSentence(text, detectedWords) {
    if (!text) return null;
    if (!detectedWords || detectedWords.length === 0) {
      return <span className="text-emerald-900 font-medium">{text}</span>;
    }

    const wordsPattern = detectedWords
      .map((d) => d.word.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"))
      .join("|");
    const regex = new RegExp(`(\\b(?:${wordsPattern})\\b)`, "gi");
    const parts = text.split(regex);

    return parts.map((part, idx) => {
      const matched = detectedWords.find(
        (d) => d.word.toLowerCase() === part.toLowerCase()
      );
      if (matched) {
        return (
          <mark
            key={idx}
            className="bg-rose-100 text-rose-800 border-b-2 border-rose-500 px-1.5 py-0.5 rounded-md font-bold mx-0.5"
            title={`${matched.category}: ${matched.explanation}`}
          >
            {part}
          </mark>
        );
      }
      return <span key={idx}>{part}</span>;
    });
  }

  const filteredLexicon = (educationData.lexicon || []).filter((item) => {
    const matchSearch =
      item.word.toLowerCase().includes(dictSearch.toLowerCase()) ||
      item.polite_replacement.toLowerCase().includes(dictSearch.toLowerCase()) ||
      item.category.toLowerCase().includes(dictSearch.toLowerCase());
    const matchSeverity =
      dictSeverity === "Semua" || item.severity === dictSeverity;
    return matchSearch && matchSeverity;
  });

  const quizQuestions = educationData.quiz_questions || [];
  const correctQuizCount = quizQuestions.reduce((acc, q) => {
    const chosenIdx = quizAnswers[q.id];
    if (chosenIdx !== undefined && q.options[chosenIdx]?.is_correct) {
      return acc + 1;
    }
    return acc;
  }, 0);

  const metrics = modelInfo?.metrics || DEFAULT_MODEL_INFO.metrics;

  return (
    <div className="min-h-screen flex flex-col bg-gradient-to-b from-sky-50 via-white to-indigo-50/40 text-slate-800">
      {/* Header Utama */}
      <header className="sticky top-0 z-30 bg-white/90 backdrop-blur-md border-b border-sky-100 shadow-sm">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 py-3.5 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="w-11 h-11 rounded-2xl bg-gradient-to-br from-sky-500 to-indigo-600 flex items-center justify-center text-white shadow-md shadow-sky-200">
              <MessageSquareHeart className="w-6 h-6" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-xl font-extrabold tracking-tight text-slate-900">
                  SapaSantun <span className="text-sky-600">AI</span>
                </h1>
                <span className="text-xs font-semibold px-2.5 py-0.5 rounded-full bg-amber-100 text-amber-800 border border-amber-200">
                  Edukasi Anak & Masyarakat
                </span>
              </div>
              <p className="text-xs text-slate-500">
                Deteksi Kalimat Offensive & Pembiasaan Bahasa Santun Sejak Dini
              </p>
            </div>
          </div>

          {/* Indikator Koneksi Backend ML */}
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={checkBackendAndLoadData}
              className={`inline-flex items-center gap-2 px-3 py-1.5 rounded-full text-xs font-semibold border transition ${
                backendOnline
                  ? "bg-emerald-50 text-emerald-800 border-emerald-200"
                  : "bg-amber-50 text-amber-800 border-amber-200"
              }`}
              title="Klik untuk memeriksa ulang status server Flask ML"
            >
              <span
                className={`w-2 h-2 rounded-full ${
                  backendOnline ? "bg-emerald-500 animate-pulse" : "bg-amber-500"
                }`}
              />
              {backendOnline
                ? "Flask ML Aktif (TF-IDF + Logistic Regression)"
                : "Mode Edukasi Lokal (Server Flask Offline)"}
              <RefreshCw className="w-3.5 h-3.5 opacity-70" />
            </button>
          </div>
        </div>

        {/* Navigasi Tab */}
        <div className="max-w-6xl mx-auto px-4 sm:px-6 flex overflow-x-auto gap-1.5 pb-2.5 pt-1">
          {[
            {
              id: "detector",
              label: "Deteksi Kalimat AI",
              icon: Sparkles,
            },
            {
              id: "education",
              label: "Zona Edukasi & Kamus Sopan",
              icon: BookOpen,
            },
            {
              id: "quiz",
              label: "Kuis Anak Hebat",
              icon: Award,
            },
            {
              id: "model",
              label: "Laboratorium Model ML",
              icon: Cpu,
            },
          ].map((tab) => {
            const Icon = tab.icon;
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActiveTab(tab.id)}
                className={`inline-flex items-center gap-2 px-4 py-2 rounded-xl text-sm font-bold whitespace-nowrap transition-all ${
                  active
                    ? "bg-sky-600 text-white shadow-sm shadow-sky-200"
                    : "text-slate-600 hover:bg-sky-50 hover:text-sky-700"
                }`}
              >
                <Icon className="w-4 h-4" />
                {tab.label}
              </button>
            );
          })}
        </div>
      </header>

      {/* Konten Utama */}
      <main className="flex-1 max-w-6xl w-full mx-auto px-4 sm:px-6 py-8">
        {/* ================= TAB 1: DETEKSI KALIMAT AI ================= */}
        {activeTab === "detector" && (
          <div className="space-y-8">
            {/* Hero Banner Ramah Anak */}
            <section className="rounded-3xl bg-gradient-to-r from-sky-600 via-indigo-600 to-violet-600 text-white p-6 sm:p-8 shadow-lg relative overflow-hidden">
              <div className="max-w-3xl space-y-3 relative z-10">
                <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-white/20 backdrop-blur-sm text-xs font-bold">
                  <HeartHandshake className="w-4 h-4" />
                  Gerakan Internet & Sekolah Ramah Anak
                </div>
                <h2 className="text-2xl sm:text-3xl font-extrabold leading-tight">
                  Cek Kalimatmu Sebelum Mengirim Pesan atau Berbicara!
                </h2>
                <p className="text-sky-100 text-sm sm:text-base leading-relaxed">
                  Apakah kalimatmu sudah sopan dan menyenangkan hati teman, atau
                  justru mengandung kata kasar (<em>offensive</em>) yang bisa
                  melukai perasaan? Mari uji bersama asisten AI kami!
                </p>
              </div>
            </section>

            <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
              {/* Kolom Kiri: Form Input & Contoh */}
              <section className="lg:col-span-7 bg-white rounded-3xl border border-slate-200/80 shadow-sm p-6 space-y-5">
                <div className="flex items-center justify-between">
                  <label
                    htmlFor="sentence-input"
                    className="text-base font-extrabold text-slate-900 flex items-center gap-2"
                  >
                    <Sparkles className="w-5 h-5 text-sky-600" />
                    Masukkan Kalimat yang Ingin Diperiksa
                  </label>
                  <span className="text-xs font-medium text-slate-400">
                    {inputText.length}/1000 karakter
                  </span>
                </div>

                <div className="relative">
                  <textarea
                    id="sentence-input"
                    rows={4}
                    maxLength={1000}
                    value={inputText}
                    onChange={(e) => setInputText(e.target.value)}
                    placeholder="Contoh: Terima kasih teman sudah membantuku mengerjakan PR hari ini..."
                    className="w-full rounded-2xl border-2 border-slate-200 focus:border-sky-500 focus:ring-4 focus:ring-sky-100 p-4 text-base text-slate-800 placeholder:text-slate-400 transition resize-none outline-none"
                  />
                </div>

                {errorMsg && (
                  <div
                    role="alert"
                    className="flex items-center gap-2 text-sm text-rose-700 bg-rose-50 border border-rose-200 px-4 py-2.5 rounded-xl"
                  >
                    <AlertTriangle className="w-4 h-4 shrink-0" />
                    {errorMsg}
                  </div>
                )}

                <div className="flex flex-wrap items-center gap-3">
                  <button
                    type="button"
                    onClick={() => handleAnalyze()}
                    disabled={isLoading}
                    className="flex-1 sm:flex-none inline-flex items-center justify-center gap-2 bg-sky-600 hover:bg-sky-700 disabled:opacity-60 text-white font-bold px-6 py-3 rounded-xl shadow-sm shadow-sky-200 transition cursor-pointer"
                  >
                    <Send className="w-4 h-4" />
                    {isLoading ? "Menganalisis Kalimat..." : "Periksa Kalimat Sekarang"}
                  </button>

                  <button
                    type="button"
                    onClick={() => {
                      setInputText("");
                      setResult(null);
                      setErrorMsg("");
                    }}
                    className="inline-flex items-center gap-1.5 px-4 py-3 rounded-xl border border-slate-200 hover:bg-slate-100 text-slate-600 text-sm font-semibold transition cursor-pointer"
                  >
                    <RotateCcw className="w-4 h-4" />
                    Reset
                  </button>
                </div>

                {/* Pilihan Contoh Kalimat Cepat */}
                <div className="pt-3 border-t border-slate-100 space-y-2.5">
                  <p className="text-xs font-bold uppercase tracking-wider text-slate-400">
                    Coba Klik Contoh Kalimat Uji:
                  </p>
                  <div className="flex flex-wrap gap-2">
                    {PRESET_EXAMPLES.map((item, idx) => (
                      <button
                        key={idx}
                        type="button"
                        onClick={() => handlePresetClick(item.text)}
                        className={`text-xs font-semibold px-3 py-1.5 rounded-xl border transition cursor-pointer ${
                          item.type === "non-offensive"
                            ? "bg-emerald-50/70 hover:bg-emerald-100 text-emerald-800 border-emerald-200"
                            : "bg-rose-50/70 hover:bg-rose-100 text-rose-800 border-rose-200"
                        }`}
                      >
                        {item.label}
                      </button>
                    ))}
                  </div>
                </div>
              </section>

              {/* Kolom Kanan: Panduan Singkat Anak */}
              <aside className="lg:col-span-5 bg-amber-50/70 rounded-3xl border border-amber-200/80 p-6 space-y-4">
                <div className="flex items-center gap-2.5 text-amber-900 font-extrabold text-base">
                  <Lightbulb className="w-5 h-5 text-amber-600 shrink-0" />
                  3 Aturan Emas Berbicara Santun (THINK)
                </div>
                <ul className="space-y-3 text-sm text-amber-950/90">
                  <li className="flex items-start gap-2.5 bg-white/80 p-3 rounded-2xl border border-amber-100">
                    <span className="w-6 h-6 rounded-full bg-amber-500 text-white font-bold text-xs flex items-center justify-center shrink-0 mt-0.5">
                      1
                    </span>
                    <div>
                      <strong>Apakah Benar & Baik? (True & Kind)</strong>
                      <p className="text-xs text-slate-600 mt-0.5">
                        Hindari mengejek fisik, kemampuan belajar, atau memanggil teman dengan sebutan hewan.
                      </p>
                    </div>
                  </li>
                  <li className="flex items-start gap-2.5 bg-white/80 p-3 rounded-2xl border border-amber-100">
                    <span className="w-6 h-6 rounded-full bg-amber-500 text-white font-bold text-xs flex items-center justify-center shrink-0 mt-0.5">
                      2
                    </span>
                    <div>
                      <strong>Apakah Bermanfaat? (Helpful)</strong>
                      <p className="text-xs text-slate-600 mt-0.5">
                        Saat teman berbuat salah, berikan saran perbaikan yang membangun, bukan makian.
                      </p>
                    </div>
                  </li>
                  <li className="flex items-start gap-2.5 bg-white/80 p-3 rounded-2xl border border-amber-100">
                    <span className="w-6 h-6 rounded-full bg-amber-500 text-white font-bold text-xs flex items-center justify-center shrink-0 mt-0.5">
                      3
                    </span>
                    <div>
                      <strong>Gunakan 3 Kata Ajaib</strong>
                      <p className="text-xs text-slate-600 mt-0.5">
                        Biasakan kata <strong>&ldquo;Tolong&rdquo;</strong>,{" "}
                        <strong>&ldquo;Maaf&rdquo;</strong>, dan{" "}
                        <strong>&ldquo;Terima Kasih&rdquo;</strong> setiap hari.
                      </p>
                    </div>
                  </li>
                </ul>
              </aside>
            </div>

            {/* ================= HASIL DETEKSI AI ================= */}
            <div aria-live="polite">
              {result && (
                <section
                  className={`rounded-3xl border-2 p-6 sm:p-8 shadow-md transition-all space-y-6 ${
                    result.is_offensive
                      ? "bg-rose-50/60 border-rose-300"
                      : "bg-emerald-50/60 border-emerald-300"
                  }`}
                >
                  {/* Baris Atas: Status Utama & Skor */}
                  <div className="flex flex-wrap items-center justify-between gap-4 border-b border-black/5 pb-5">
                    <div className="flex items-center gap-4">
                      <div
                        className={`w-14 h-14 rounded-2xl flex items-center justify-center text-white shadow-md shrink-0 ${
                          result.is_offensive ? "bg-rose-600" : "bg-emerald-600"
                        }`}
                      >
                        {result.is_offensive ? (
                          <ShieldAlert className="w-8 h-8" />
                        ) : (
                          <ShieldCheck className="w-8 h-8" />
                        )}
                      </div>
                      <div>
                        <div className="flex flex-wrap items-center gap-2">
                          <span
                            className={`text-xs font-extrabold uppercase tracking-wider px-3 py-1 rounded-full ${
                              result.is_offensive
                                ? "bg-rose-200 text-rose-900"
                                : "bg-emerald-200 text-emerald-900"
                            }`}
                          >
                            {result.is_offensive ? "OFFENSIVE" : "NON-OFFENSIVE"}
                          </span>
                          <span className="text-xs font-bold px-2.5 py-1 rounded-full bg-white/80 text-slate-700 border border-slate-200">
                            Kategori: {result.category}
                          </span>
                          <span
                            className={`text-xs font-bold px-2.5 py-1 rounded-full ${
                              result.severity === "Tinggi"
                                ? "bg-rose-600 text-white"
                                : result.severity === "Sedang"
                                ? "bg-amber-500 text-white"
                                : result.severity === "Ringan"
                                ? "bg-yellow-200 text-yellow-900"
                                : "bg-emerald-600 text-white"
                            }`}
                          >
                            Tingkat Bahaya: {result.severity}
                          </span>
                        </div>
                        <h3
                          className={`text-xl sm:text-2xl font-extrabold mt-1.5 ${
                            result.is_offensive ? "text-rose-950" : "text-emerald-950"
                          }`}
                        >
                          {result.label_id}
                        </h3>
                      </div>
                    </div>

                    {/* Indikator Skor Keyakinan Model */}
                    <div className="bg-white rounded-2xl p-4 border border-slate-200/80 min-w-[210px] shadow-sm">
                      <div className="flex items-center justify-between text-xs font-bold text-slate-500 mb-1.5">
                        <span>Skor Indikasi Offensive</span>
                        <span
                          className={
                            result.is_offensive ? "text-rose-600" : "text-emerald-600"
                          }
                        >
                          {result.offensive_probability}%
                        </span>
                      </div>
                      <div className="w-full h-3 bg-slate-100 rounded-full overflow-hidden">
                        <div
                          className={`h-full rounded-full transition-all duration-500 ${
                            result.is_offensive ? "bg-rose-500" : "bg-emerald-500"
                          }`}
                          style={{
                            width: `${Math.max(5, result.offensive_probability)}%`,
                          }}
                        />
                      </div>
                      <p className="text-[11px] text-slate-500 mt-1.5">
                        Keyakinan Prediksi AI: <strong>{result.confidence}%</strong>
                      </p>
                    </div>
                  </div>

                  {/* Kalimat dengan Highlight Kata Kasar */}
                  <div className="bg-white rounded-2xl p-4 sm:p-5 border border-slate-200/80 space-y-2">
                    <p className="text-xs font-bold uppercase tracking-wider text-slate-400">
                      Pemeriksaan Kata pada Kalimatmu:
                    </p>
                    <p className="text-lg leading-relaxed">
                      &ldquo;
                      {renderHighlightedSentence(
                        result.text,
                        result.detected_words
                      )}
                      &rdquo;
                    </p>
                  </div>

                  {/* Pesan Edukasi & Saran Perbaikan Sopan */}
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                    <div className="bg-white rounded-2xl p-5 border border-slate-200/80 space-y-2">
                      <div className="flex items-center gap-2 font-extrabold text-slate-900 text-sm">
                        {result.is_offensive ? (
                          <Frown className="w-5 h-5 text-rose-500" />
                        ) : (
                          <Smile className="w-5 h-5 text-emerald-500" />
                        )}
                        Pesan Edukasi untuk Kamu
                      </div>
                      <p className="text-sm text-slate-700 leading-relaxed">
                        {result.educational_message}
                      </p>
                    </div>

                    {result.is_offensive && (
                      <div className="bg-sky-50 rounded-2xl p-5 border border-sky-200 space-y-3">
                        <div className="flex items-center justify-between">
                          <span className="text-sm font-extrabold text-sky-950 flex items-center gap-2">
                            <Sparkles className="w-4 h-4 text-sky-600" />
                            Saran Perbaikan Kalimat Sopan
                          </span>
                        </div>
                        <p className="text-sm text-sky-900 font-medium bg-white p-3 rounded-xl border border-sky-100">
                          {result.polite_suggestion}
                        </p>
                        <button
                          type="button"
                          onClick={handleApplyPoliteSuggestion}
                          className="inline-flex items-center gap-1.5 text-xs font-bold bg-sky-600 hover:bg-sky-700 text-white px-3.5 py-2 rounded-xl transition cursor-pointer"
                        >
                          <CheckCircle2 className="w-4 h-4" />
                          Gunakan Kalimat Sopan Ini
                        </button>
                      </div>
                    )}
                  </div>

                  {/* Rincian Kata Kasar yang Terdeteksi */}
                  {result.detected_words && result.detected_words.length > 0 && (
                    <div className="space-y-3">
                      <h4 className="text-sm font-extrabold text-rose-950">
                        Mengapa Kata Ini Tidak Boleh Digunakan?
                      </h4>
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                        {result.detected_words.map((item, idx) => (
                          <div
                            key={idx}
                            className="bg-white rounded-2xl p-4 border border-rose-200 flex flex-col justify-between gap-2"
                          >
                            <div className="flex items-center justify-between gap-2">
                              <span className="font-extrabold text-rose-700 bg-rose-100 px-2.5 py-0.5 rounded-lg text-sm">
                                &ldquo;{item.word}&rdquo;
                              </span>
                              <span className="text-xs font-semibold text-emerald-800 bg-emerald-100 px-2.5 py-0.5 rounded-lg">
                                Ganti dengan: &ldquo;{item.polite_replacement}&rdquo;
                              </span>
                            </div>
                            <p className="text-xs text-slate-600 leading-relaxed">
                              {item.explanation}
                            </p>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {/* Rincian Skor Model ML */}
                  {result.model_breakdown && (
                    <div className="bg-white/80 rounded-2xl px-4 py-3 border border-slate-200/70 flex flex-wrap items-center justify-between gap-3 text-xs text-slate-600">
                      <span className="font-bold text-slate-700 flex items-center gap-1.5">
                        <Cpu className="w-4 h-4 text-indigo-600" />
                        Detail Skor Model Machine Learning:
                      </span>
                      <div className="flex flex-wrap gap-4">
                        <span>
                          Logistic Regression:{" "}
                          <strong>
                            {result.model_breakdown.logistic_regression_score}%
                          </strong>
                        </span>
                        <span>
                          Naive Bayes:{" "}
                          <strong>{result.model_breakdown.naive_bayes_score}%</strong>
                        </span>
                        <span>
                          Skor Gabungan (Hybrid):{" "}
                          <strong>{result.model_breakdown.hybrid_final_score}%</strong>
                        </span>
                      </div>
                    </div>
                  )}
                </section>
              )}
            </div>

            {/* Riwayat Pemeriksaan Kalimat */}
            {history.length > 0 && (
              <section className="bg-white rounded-3xl border border-slate-200/80 p-6 space-y-4">
                <div className="flex items-center justify-between">
                  <h3 className="text-base font-extrabold text-slate-900 flex items-center gap-2">
                    <History className="w-5 h-5 text-sky-600" />
                    Riwayat Pemeriksaan Kalimat Sesi Ini
                  </h3>
                  <button
                    type="button"
                    onClick={() => setHistory([])}
                    className="text-xs text-slate-400 hover:text-slate-600 font-semibold cursor-pointer"
                  >
                    Bersihkan Riwayat
                  </button>
                </div>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                  {history.map((item, idx) => (
                    <div
                      key={idx}
                      onClick={() => handlePresetClick(item.text)}
                      className="p-3.5 rounded-2xl border border-slate-200 hover:border-sky-300 cursor-pointer transition flex items-start justify-between gap-3 bg-slate-50/50"
                    >
                      <div className="space-y-1">
                        <p className="text-sm font-medium text-slate-800 line-clamp-1">
                          &ldquo;{item.text}&rdquo;
                        </p>
                        <p className="text-xs text-slate-500">{item.category}</p>
                      </div>
                      <span
                        className={`text-[11px] font-bold px-2.5 py-1 rounded-full shrink-0 ${
                          item.is_offensive
                            ? "bg-rose-100 text-rose-800"
                            : "bg-emerald-100 text-emerald-800"
                        }`}
                      >
                        {item.is_offensive ? "Offensive" : "Sopan"} (
                        {item.offensive_probability}%)
                      </span>
                    </div>
                  ))}
                </div>
              </section>
            )}
          </div>
        )}

        {/* ================= TAB 2: ZONA EDUKASI & KAMUS SOPAN ================= */}
        {activeTab === "education" && (
          <div className="space-y-10">
            {/* Bagian 1: Mengapa Kita Harus Menghindari Bahasa Kasar? */}
            <section className="space-y-4">
              <div className="max-w-2xl">
                <h2 className="text-2xl font-extrabold text-slate-900">
                  Mengapa Bahasa Kasar Berbahaya bagi Anak & Masyarakat?
                </h2>
                <p className="text-sm text-slate-600 mt-1">
                  Kata-kata memiliki kekuatan besar. Kalimat yang baik menumbuhkan
                  semangat, sedangkan kalimat kasar meninggalkan luka di hati teman.
                </p>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
                {(educationData.impacts || []).map((impact) => (
                  <div
                    key={impact.id}
                    className="bg-white rounded-3xl p-6 border border-slate-200/80 shadow-sm space-y-3"
                  >
                    <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-sky-50 text-sky-700 text-xs font-extrabold">
                      <HeartHandshake className="w-4 h-4" />
                      Dampak Penting
                    </div>
                    <h3 className="text-lg font-extrabold text-slate-900">
                      {impact.title}
                    </h3>
                    <p className="text-sm text-slate-600 leading-relaxed">
                      {impact.description}
                    </p>
                    <div className="bg-amber-50/80 border border-amber-200/70 rounded-2xl p-3.5 text-xs text-amber-950 font-medium">
                      <strong>Pesan Sahabat:</strong> {impact.child_advice}
                    </div>
                  </div>
                ))}
              </div>
            </section>

            {/* Bagian 2: Panduan Ubah Kalimat Kasar Jadi Kalimat Hebat */}
            <section className="bg-white rounded-3xl border border-slate-200/80 p-6 sm:p-8 shadow-sm space-y-5">
              <div>
                <h3 className="text-xl font-extrabold text-slate-900">
                  Contoh Mengubah Kalimat Kasar Menjadi Kalimat Santun
                </h3>
                <p className="text-sm text-slate-500 mt-1">
                  Klik tombol &ldquo;Uji di AI&rdquo; untuk melihat bagaimana model
                  Machine Learning membedakan kedua kalimat ini!
                </p>
              </div>

              <div className="space-y-4">
                {(educationData.polite_dictionary || []).map((row, idx) => (
                  <div
                    key={idx}
                    className="rounded-2xl border border-slate-200 p-4 sm:p-5 bg-slate-50/50 space-y-3"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-bold uppercase tracking-wider text-sky-700 bg-sky-100 px-2.5 py-1 rounded-lg">
                        Situasi: {row.situation}
                      </span>
                      <span className="text-xs font-semibold text-slate-500">
                        {row.category}
                      </span>
                    </div>

                    <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                      <div className="bg-rose-50 border border-rose-200 rounded-xl p-3.5 flex items-start justify-between gap-2">
                        <div>
                          <span className="text-[11px] font-extrabold text-rose-700 uppercase">
                            Jangan Katakan (Offensive):
                          </span>
                          <p className="text-sm font-semibold text-rose-950 mt-0.5">
                            &ldquo;{row.bad_example}&rdquo;
                          </p>
                        </div>
                        <button
                          type="button"
                          onClick={() => handlePresetClick(row.bad_example)}
                          className="text-xs font-bold px-2.5 py-1 rounded-lg bg-white text-rose-700 border border-rose-200 hover:bg-rose-100 shrink-0 cursor-pointer"
                        >
                          Uji di AI
                        </button>
                      </div>

                      <div className="bg-emerald-50 border border-emerald-200 rounded-xl p-3.5 flex items-start justify-between gap-2">
                        <div>
                          <span className="text-[11px] font-extrabold text-emerald-700 uppercase">
                            Katakan Ini (Non-Offensive):
                          </span>
                          <p className="text-sm font-semibold text-emerald-950 mt-0.5">
                            &ldquo;{row.good_example}&rdquo;
                          </p>
                        </div>
                        <button
                          type="button"
                          onClick={() => handlePresetClick(row.good_example)}
                          className="text-xs font-bold px-2.5 py-1 rounded-lg bg-white text-emerald-700 border border-emerald-200 hover:bg-emerald-100 shrink-0 cursor-pointer"
                        >
                          Uji di AI
                        </button>
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            </section>

            {/* Bagian 3: Kamus Kata Pengganti Sopan */}
            <section className="bg-white rounded-3xl border border-slate-200/80 p-6 sm:p-8 shadow-sm space-y-5">
              <div className="flex flex-wrap items-center justify-between gap-4">
                <div>
                  <h3 className="text-xl font-extrabold text-slate-900">
                    Kamus Kata Pengganti Sopan
                  </h3>
                  <p className="text-sm text-slate-500">
                    Daftar kata yang tergolong kasar beserta alasan edukatif dan
                    kata pengganti yang lebih santun.
                  </p>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <div className="relative">
                    <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
                    <input
                      type="text"
                      value={dictSearch}
                      onChange={(e) => setDictSearch(e.target.value)}
                      placeholder="Cari kata..."
                      className="pl-9 pr-3 py-2 rounded-xl border border-slate-200 text-sm focus:border-sky-500 outline-none"
                    />
                  </div>
                  <select
                    value={dictSeverity}
                    onChange={(e) => setDictSeverity(e.target.value)}
                    aria-label="Filter Tingkat Bahaya"
                    className="px-3 py-2 rounded-xl border border-slate-200 text-sm bg-white outline-none"
                  >
                    <option value="Semua">Semua Tingkat</option>
                    <option value="Ringan">Ringan</option>
                    <option value="Sedang">Sedang</option>
                    <option value="Tinggi">Tinggi</option>
                  </select>
                </div>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                {filteredLexicon.map((item, idx) => (
                  <div
                    key={idx}
                    className="rounded-2xl border border-slate-200 p-4 space-y-2 hover:border-sky-200 transition"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <span className="text-sm font-extrabold text-rose-700 bg-rose-50 border border-rose-200 px-2.5 py-0.5 rounded-lg">
                          {item.word}
                        </span>
                        <ArrowRight className="w-4 h-4 text-slate-400" />
                        <span className="text-sm font-extrabold text-emerald-700 bg-emerald-50 border border-emerald-200 px-2.5 py-0.5 rounded-lg">
                          {item.polite_replacement}
                        </span>
                      </div>
                      <span className="text-[11px] font-bold px-2 py-0.5 rounded-md bg-slate-100 text-slate-600">
                        {item.category}
                      </span>
                    </div>
                    <p className="text-xs text-slate-600 leading-relaxed">
                      {item.explanation}
                    </p>
                  </div>
                ))}
              </div>
            </section>
          </div>
        )}

        {/* ================= TAB 3: KUIS ANAK HEBAT ================= */}
        {activeTab === "quiz" && (
          <div className="max-w-3xl mx-auto space-y-6">
            <div className="bg-gradient-to-r from-amber-500 to-orange-500 rounded-3xl p-6 sm:p-8 text-white shadow-md flex flex-wrap items-center justify-between gap-4">
              <div className="space-y-1">
                <span className="text-xs font-extrabold uppercase tracking-wider bg-white/20 px-3 py-1 rounded-full">
                  Latihan Empati & Bahasa Santun
                </span>
                <h2 className="text-2xl font-extrabold mt-2">
                  Kuis Anak Hebat: Pilih Kalimat yang Paling Sopan!
                </h2>
                <p className="text-sm text-amber-50">
                  Baca situasinya dan pilih kalimat terbaik yang tidak menyakiti
                  perasaan temanmu.
                </p>
              </div>
              <div className="bg-white/20 backdrop-blur-sm rounded-2xl px-5 py-3 text-center">
                <p className="text-xs font-bold uppercase">Skor Kamu</p>
                <p className="text-3xl font-extrabold">
                  {correctQuizCount} / {quizQuestions.length}
                </p>
              </div>
            </div>

            <div className="space-y-6">
              {quizQuestions.map((q, qIndex) => {
                const selectedIdx = quizAnswers[q.id];
                return (
                  <div
                    key={q.id}
                    className="bg-white rounded-3xl border border-slate-200/80 p-6 shadow-sm space-y-4"
                  >
                    <div className="flex items-start gap-3">
                      <span className="w-8 h-8 rounded-xl bg-sky-100 text-sky-700 font-extrabold text-sm flex items-center justify-center shrink-0">
                        {qIndex + 1}
                      </span>
                      <h3 className="text-base font-extrabold text-slate-900 leading-snug">
                        {q.scenario}
                      </h3>
                    </div>

                    <div className="space-y-2.5 pl-0 sm:pl-11">
                      {q.options.map((opt, oIndex) => {
                        const isSelected = selectedIdx === oIndex;
                        let btnStyle =
                          "border-slate-200 hover:border-sky-300 bg-slate-50/60 text-slate-800";
                        if (isSelected) {
                          btnStyle = opt.is_correct
                            ? "border-emerald-500 bg-emerald-50 text-emerald-950"
                            : "border-rose-500 bg-rose-50 text-rose-950";
                        }

                        return (
                          <div key={oIndex} className="space-y-1.5">
                            <button
                              type="button"
                              onClick={() =>
                                setQuizAnswers((prev) => ({
                                  ...prev,
                                  [q.id]: oIndex,
                                }))
                              }
                              className={`w-full text-left p-4 rounded-2xl border-2 font-semibold text-sm transition flex items-center justify-between gap-3 cursor-pointer ${btnStyle}`}
                            >
                              <span>&ldquo;{opt.text}&rdquo;</span>
                              {isSelected &&
                                (opt.is_correct ? (
                                  <CheckCircle2 className="w-5 h-5 text-emerald-600 shrink-0" />
                                ) : (
                                  <AlertTriangle className="w-5 h-5 text-rose-600 shrink-0" />
                                ))}
                            </button>

                            {isSelected && (
                              <p
                                className={`text-xs px-3.5 py-2 rounded-xl font-medium ${
                                  opt.is_correct
                                    ? "bg-emerald-100/70 text-emerald-900"
                                    : "bg-rose-100/70 text-rose-900"
                                }`}
                              >
                                {opt.feedback}
                              </p>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  </div>
                );
              })}
            </div>

            {Object.keys(quizAnswers).length === quizQuestions.length && (
              <div className="bg-emerald-50 border-2 border-emerald-300 rounded-3xl p-6 text-center space-y-3">
                <Award className="w-12 h-12 text-emerald-600 mx-auto" />
                <h3 className="text-xl font-extrabold text-emerald-950">
                  Selamat! Kamu Menyelesaikan Kuis Anak Hebat ({correctQuizCount}/
                  {quizQuestions.length} Benar)
                </h3>
                <p className="text-sm text-emerald-800 max-w-xl mx-auto">
                  Anak yang hebat selalu berpikir sebelum berbicara dan memilih
                  kata-kata yang menghargai perasaan sesama.
                </p>
                <button
                  type="button"
                  onClick={() => {
                    setQuizAnswers({});
                    setQuizSubmitted(false);
                  }}
                  className="inline-flex items-center gap-2 bg-emerald-600 hover:bg-emerald-700 text-white text-sm font-bold px-5 py-2.5 rounded-xl transition cursor-pointer"
                >
                  <RotateCcw className="w-4 h-4" />
                  Ulangi Kuis
                </button>
              </div>
            )}
          </div>
        )}

        {/* ================= TAB 4: LABORATORIUM MODEL ML ================= */}
        {activeTab === "model" && (
          <div className="space-y-8">
            <section className="bg-white rounded-3xl border border-slate-200/80 p-6 sm:p-8 shadow-sm space-y-6">
              <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-100 pb-5">
                <div>
                  <span className="text-xs font-extrabold uppercase tracking-wider text-indigo-600 bg-indigo-50 px-3 py-1 rounded-full">
                    Arsitektur Machine Learning Backend
                  </span>
                  <h2 className="text-2xl font-extrabold text-slate-900 mt-2">
                    Bagaimana AI Mendeteksi Kalimat Offensive?
                  </h2>
                  <p className="text-sm text-slate-500 mt-0.5">
                    Menggunakan ekstraksi fitur{" "}
                    <strong>TF-IDF (Word &amp; Character N-Gram)</strong> yang
                    dipadukan dengan klasifikasi{" "}
                    <strong>Logistic Regression</strong> &amp;{" "}
                    <strong>Multinomial Naive Bayes</strong> di Python Flask.
                  </p>
                </div>

                <div className="flex gap-3">
                  <div className="bg-slate-50 border border-slate-200 rounded-2xl px-4 py-3 text-center">
                    <p className="text-xs text-slate-500 font-semibold">
                      Total Dataset
                    </p>
                    <p className="text-2xl font-extrabold text-slate-900">
                      {metrics.dataset_size} Kalimat
                    </p>
                  </div>
                  <div className="bg-slate-50 border border-slate-200 rounded-2xl px-4 py-3 text-center">
                    <p className="text-xs text-slate-500 font-semibold">
                      Kosakata TF-IDF
                    </p>
                    <p className="text-2xl font-extrabold text-indigo-600">
                      {metrics.vocabulary_size} Fitur
                    </p>
                  </div>
                </div>
              </div>

              {/* Perbandingan Metrik Evaluasi 5-Fold Cross Validation */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                <div className="rounded-2xl border border-sky-200 bg-sky-50/40 p-5 space-y-4">
                  <div className="flex items-center justify-between">
                    <h3 className="font-extrabold text-slate-900">
                      1. TF-IDF + Logistic Regression (Model Utama)
                    </h3>
                    <span className="text-xs font-bold bg-sky-600 text-white px-2.5 py-0.5 rounded-full">
                      Aktif
                    </span>
                  </div>
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                    {[
                      {
                        label: "Accuracy",
                        val: metrics.cv_metrics?.logistic_regression?.accuracy,
                      },
                      {
                        label: "Precision",
                        val: metrics.cv_metrics?.logistic_regression?.precision,
                      },
                      {
                        label: "Recall",
                        val: metrics.cv_metrics?.logistic_regression?.recall,
                      },
                      {
                        label: "F1-Score",
                        val: metrics.cv_metrics?.logistic_regression?.f1_score,
                      },
                    ].map((m, i) => (
                      <div
                        key={i}
                        className="bg-white rounded-xl p-3 border border-sky-100 text-center"
                      >
                        <p className="text-xs text-slate-500 font-medium">
                          {m.label}
                        </p>
                        <p className="text-lg font-extrabold text-sky-700">
                          {m.val}%
                        </p>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="rounded-2xl border border-indigo-200 bg-indigo-50/40 p-5 space-y-4">
                  <div className="flex items-center justify-between">
                    <h3 className="font-extrabold text-slate-900">
                      2. TF-IDF + Multinomial Naive Bayes (Pembanding)
                    </h3>
                    <span className="text-xs font-bold bg-indigo-600 text-white px-2.5 py-0.5 rounded-full">
                      Ensemble
                    </span>
                  </div>
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                    {[
                      {
                        label: "Accuracy",
                        val: metrics.cv_metrics?.naive_bayes?.accuracy,
                      },
                      {
                        label: "Precision",
                        val: metrics.cv_metrics?.naive_bayes?.precision,
                      },
                      {
                        label: "Recall",
                        val: metrics.cv_metrics?.naive_bayes?.recall,
                      },
                      {
                        label: "F1-Score",
                        val: metrics.cv_metrics?.naive_bayes?.f1_score,
                      },
                    ].map((m, i) => (
                      <div
                        key={i}
                        className="bg-white rounded-xl p-3 border border-indigo-100 text-center"
                      >
                        <p className="text-xs text-slate-500 font-medium">
                          {m.label}
                        </p>
                        <p className="text-lg font-extrabold text-indigo-700">
                          {m.val}%
                        </p>
                      </div>
                    ))}
                  </div>
                </div>
              </div>

              {/* Bobot Fitur Kata Tertinggi (Top Features) */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-6 pt-2">
                <div className="border border-slate-200 rounded-2xl p-5 space-y-3">
                  <h4 className="text-sm font-extrabold text-rose-800">
                    Bobot Kata Pemicu Offensive Tertinggi (Koefisien Positif)
                  </h4>
                  <div className="flex flex-wrap gap-2">
                    {(metrics.top_offensive_features || []).map((f, i) => (
                      <span
                        key={i}
                        className="text-xs font-bold bg-rose-50 text-rose-800 border border-rose-200 px-3 py-1.5 rounded-xl"
                      >
                        {f.term}{" "}
                        <span className="text-rose-500 font-normal">
                          (+{f.weight})
                        </span>
                      </span>
                    ))}
                  </div>
                </div>

                <div className="border border-slate-200 rounded-2xl p-5 space-y-3">
                  <h4 className="text-sm font-extrabold text-emerald-800">
                    Bobot Kata Indikator Sopan Tertinggi (Koefisien Negatif)
                  </h4>
                  <div className="flex flex-wrap gap-2">
                    {(metrics.top_polite_features || []).map((f, i) => (
                      <span
                        key={i}
                        className="text-xs font-bold bg-emerald-50 text-emerald-800 border border-emerald-200 px-3 py-1.5 rounded-xl"
                      >
                        {f.term}{" "}
                        <span className="text-emerald-600 font-normal">
                          ({f.weight})
                        </span>
                      </span>
                    ))}
                  </div>
                </div>
              </div>
            </section>

            {/* Form Latih Tambahan Kalimat Baru */}
            <section className="bg-white rounded-3xl border border-slate-200/80 p-6 sm:p-8 shadow-sm space-y-4">
              <div className="flex items-center gap-2.5">
                <PlusCircle className="w-6 h-6 text-sky-600" />
                <div>
                  <h3 className="text-lg font-extrabold text-slate-900">
                    Ajari AI Kalimat Baru (Retrain Model Langsung)
                  </h3>
                  <p className="text-xs text-slate-500">
                    Guru atau orang tua dapat menambahkan contoh kalimat baru ke
                    dataset dan melatih ulang model ML secara instan.
                  </p>
                </div>
              </div>

              <form
                onSubmit={handleAddTrainingSample}
                className="grid grid-cols-1 md:grid-cols-12 gap-4 pt-2"
              >
                <div className="md:col-span-6">
                  <label className="block text-xs font-bold text-slate-600 mb-1">
                    Kalimat Latih Baru
                  </label>
                  <input
                    type="text"
                    required
                    value={newSampleText}
                    onChange={(e) => setNewSampleText(e.target.value)}
                    placeholder="Contoh: Ayo kita bermain bersama dengan rukun..."
                    className="w-full px-4 py-2.5 rounded-xl border border-slate-200 text-sm focus:border-sky-500 outline-none"
                  />
                </div>

                <div className="md:col-span-3">
                  <label className="block text-xs font-bold text-slate-600 mb-1">
                    Label Kelas
                  </label>
                  <select
                    value={newSampleLabel}
                    onChange={(e) => setNewSampleLabel(Number(e.target.value))}
                    className="w-full px-3 py-2.5 rounded-xl border border-slate-200 text-sm bg-white outline-none"
                  >
                    <option value={0}>0 — Non-Offensive (Sopan)</option>
                    <option value={1}>1 — Offensive (Kasar)</option>
                  </select>
                </div>

                <div className="md:col-span-3 flex items-end">
                  <button
                    type="submit"
                    disabled={isTraining}
                    className="w-full bg-indigo-600 hover:bg-indigo-700 disabled:opacity-60 text-white font-bold text-sm py-2.5 px-4 rounded-xl transition cursor-pointer"
                  >
                    {isTraining ? "Melatih Model..." : "Tambah & Latih Ulang"}
                  </button>
                </div>
              </form>

              {trainStatus && (
                <p className="text-xs font-semibold text-sky-800 bg-sky-50 border border-sky-200 px-4 py-2.5 rounded-xl">
                  {trainStatus}
                </p>
              )}
            </section>
          </div>
        )}
      </main>

      {/* Footer */}
      <footer className="bg-white border-t border-slate-200/70 py-6 mt-12">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 flex flex-wrap items-center justify-between gap-4 text-xs text-slate-500">
          <div className="flex items-center gap-2 font-semibold text-slate-700">
            <MessageSquareHeart className="w-4 h-4 text-sky-600" />
            <span>
              SapaSantun AI — Aplikasi Edukasi Pencegahan Bahasa Kasar Sejak Dini
            </span>
          </div>
          <p>
            Dibangun dengan React + Vite + Tailwind CSS &amp; Python Flask
            (Scikit-Learn TF-IDF + Logistic Regression)
          </p>
        </div>
      </footer>
    </div>
  );
}
