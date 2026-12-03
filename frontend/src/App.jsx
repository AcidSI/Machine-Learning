import React, { useState, useEffect } from "react";
import {
  ShieldCheck,
  ShieldAlert,
  Sparkles,
  Cpu,
  Send,
  RotateCcw,
  CheckCircle2,
  AlertTriangle,
  HeartHandshake,
  Lightbulb,
  RefreshCw,
  History,
  Smile,
  Frown,
  Globe,
  MessageSquareHeart,
  Users,
  Lock,
} from "lucide-react";
import {
  PRESET_EXAMPLES,
  fallbackPredictClient,
} from "./utils/localFallback";

const API_BASE = import.meta.env.VITE_API_URL || "http://127.0.0.1:5000";

export default function App() {
  const [backendOnline, setBackendOnline] = useState(false);
  const [algorithmName, setAlgorithmName] = useState("Bi-GRU (Hybrid_BiGRU_FastText)");
  const [modelMeta, setModelMeta] = useState({
    model_name: "Bi-GRU",
    best_model: "Bi-GRU",
    keras_model_name: "Hybrid_BiGRU_FastText",
    model_file: "model_gru_ofensif.keras",
    tokenizer_file: "tokenizer_ofensif.pkl",
    max_words: 15000,
    max_len: 64,
    threshold: 0.55,
    threshold_normal: 0.55,
    threshold_short: 0.82,
    short_word_limit: 4,
  });

  // State Deteksi Kalimat AI
  const [inputText, setInputText] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);

  useEffect(() => {
    checkBackendStatus();
  }, []);

  async function checkBackendStatus() {
    try {
      const healthRes = await fetch(`${API_BASE}/api/health`);
      if (healthRes.ok) {
        const json = await healthRes.json();
        setBackendOnline(true);
        if (json.algorithm || json.model) {
          setAlgorithmName(json.algorithm || json.model);
        }
        if (json.model_metadata) setModelMeta(json.model_metadata);
      } else {
        setBackendOnline(false);
      }
    } catch {
      setBackendOnline(false);
    }
  }

  async function handleAnalyze(customText) {
    const targetText = (
      typeof customText === "string" ? customText : inputText
    ).trim();

    if (!targetText) {
      setErrorMsg(
        "Yuk, ketik atau pilih contoh komentar media sosial terlebih dahulu untuk diperiksa!"
      );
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
      const payload = json.data || {
        ...json,
        text: json.input || targetText,
        is_offensive: json.prediction === 1,
        offensive_probability: json.probability,
        threshold: json.threshold_used,
      };
      setResult(payload);
      setHistory((prev) => [payload, ...prev.slice(0, 5)]);
    } catch {
      setBackendOnline(false);
      const localRes = fallbackPredictClient(targetText);
      setResult(localRes);
      setHistory((prev) => [localRes, ...prev.slice(0, 5)]);
    } finally {
      setIsLoading(false);
    }
  }

  function handlePresetClick(presetText) {
    setInputText(presetText);
    handleAnalyze(presetText);
  }

  const offensivePct = result?.offensive_probability ?? 0;
  const nonOffensivePct =
    result?.non_offensive_probability ?? Number((100 - offensivePct).toFixed(1));

  return (
    <div className="min-h-screen flex flex-col bg-gradient-to-b from-blue-50/70 via-white to-sky-50/50 text-slate-800">
      {/* Top Bar Resmi Instansi Komdigi */}
      <div className="bg-blue-950 text-blue-100 text-xs py-2 px-4 border-b border-blue-900">
        <div className="max-w-6xl mx-auto flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 font-semibold">
            <span className="inline-block w-2 h-2 rounded-full bg-cyan-400" />
            <span>
              KEMENTERIAN KOMUNIKASI DAN DIGITAL REPUBLIK INDONESIA (KOMDIGI)
            </span>
          </div>
          <span className="text-blue-200/90 font-medium">
            Program Edukasi Literasi &amp; Etika Bermedia Sosial Ramah Anak
          </span>
        </div>
      </div>

      {/* Header Utama */}
      <header className="sticky top-0 z-30 bg-white/95 backdrop-blur-md border-b border-blue-100 shadow-sm">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 py-4 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3.5">
            <div className="w-12 h-12 rounded-2xl bg-gradient-to-br from-blue-700 via-blue-600 to-cyan-500 flex items-center justify-center text-white shadow-md shadow-blue-200 shrink-0">
              <Globe className="w-6 h-6" />
            </div>
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <h1 className="text-lg sm:text-xl font-extrabold tracking-tight text-blue-950">
                  KOMDIGI{" "}
                  <span className="text-blue-600">Sahabat Tunas Digital</span>
                </h1>
                <span className="text-[11px] font-bold px-2.5 py-0.5 rounded-full bg-amber-100 text-amber-900 border border-amber-300">
                  Deteksi Kalimat AI
                </span>
              </div>
              <p className="text-xs text-slate-500 font-medium">
                Kementerian Komunikasi dan Digital — Cegah Bahasa Kasar &amp;
                Cyberbullying Sejak Dini
              </p>
            </div>
          </div>

          {/* Indikator Status Model AI */}
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={checkBackendStatus}
              className={`inline-flex items-center gap-2 px-3.5 py-1.5 rounded-full text-xs font-semibold border transition cursor-pointer ${
                backendOnline
                  ? "bg-emerald-50 text-emerald-800 border-emerald-200"
                  : "bg-amber-50 text-amber-800 border-amber-200"
              }`}
              title="Klik untuk menyegarkan status koneksi server AI"
            >
              <span
                className={`w-2 h-2 rounded-full ${
                  backendOnline
                    ? "bg-emerald-500 animate-pulse"
                    : "bg-amber-500"
                }`}
              />
              {backendOnline
                ? `Server AI Komdigi Aktif (${algorithmName})`
                : "Mode Simulasi Lokal (Server Flask Offline)"}
              <RefreshCw className="w-3.5 h-3.5 opacity-70" />
            </button>
          </div>
        </div>
      </header>

      {/* Konten Utama (Fokus Deteksi Kalimat AI & Etika Medsos Anak) */}
      <main className="flex-1 max-w-6xl w-full mx-auto px-4 sm:px-6 py-8 space-y-8">
        {/* Hero Banner Komdigi */}
        <section className="rounded-3xl bg-gradient-to-r from-blue-900 via-blue-700 to-cyan-600 text-white p-6 sm:p-8 shadow-lg relative overflow-hidden">
          <div className="max-w-3xl space-y-3.5 relative z-10">
            <div className="inline-flex items-center gap-2 px-3.5 py-1 rounded-full bg-white/15 backdrop-blur-sm text-xs font-bold border border-white/20">
              <HeartHandshake className="w-4 h-4 text-amber-300" />
              Kampanye Ruang Digital Aman &amp; Santun untuk Anak Indonesia
            </div>
            <h2 className="text-2xl sm:text-3xl font-extrabold leading-tight">
              Saring Sebelum Sharing! Periksa Komentar Media Sosialmu dengan AI
            </h2>
            <p className="text-blue-100 text-sm sm:text-base leading-relaxed">
              Setiap komentar di media sosial, grup percakapan, maupun{" "}
              <em>chat game online</em> meninggalkan jejak digital. Yuk, cek
              apakah kalimatmu sudah sopan (<strong>Non-Offensive</strong>) atau
              mengandung unsur kasar (<strong>Offensive</strong>) menggunakan
              model Deep Learning <strong>Bidirectional GRU</strong>!
            </p>
          </div>
        </section>

        {/* Grid Area Deteksi Kalimat AI & Pedoman Etika Medsos */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
          {/* Kolom Kiri: Form Deteksi Kalimat AI */}
          <section className="lg:col-span-7 bg-white rounded-3xl border border-blue-100 shadow-sm p-6 space-y-5">
            <div className="flex items-center justify-between">
              <label
                htmlFor="sentence-input"
                className="text-base font-extrabold text-blue-950 flex items-center gap-2"
              >
                <Sparkles className="w-5 h-5 text-blue-600" />
                Deteksi Kalimat &amp; Komentar Media Sosial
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
                placeholder="Ketik komentar media sosial atau pesan chat yang ingin kamu kirimkan kepada teman..."
                className="w-full rounded-2xl border-2 border-slate-200 focus:border-blue-600 focus:ring-4 focus:ring-blue-100 p-4 text-base text-slate-800 placeholder:text-slate-400 transition resize-none outline-none"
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
                className="flex-1 sm:flex-none inline-flex items-center justify-center gap-2 bg-blue-700 hover:bg-blue-800 disabled:opacity-60 text-white font-bold px-6 py-3 rounded-xl shadow-sm shadow-blue-200 transition cursor-pointer"
              >
                <Send className="w-4 h-4" />
                {isLoading
                  ? "Menganalisis Kalimat..."
                  : "Periksa Etika Kalimat (AI)"}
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
                Bersihkan
              </button>
            </div>

            {/* Contoh Kalimat Uji Sekali Klik */}
            <div className="pt-3 border-t border-slate-100 space-y-2.5">
              <p className="text-xs font-bold uppercase tracking-wider text-slate-400">
                Coba Klik Contoh Komentar di Media Sosial / Game:
              </p>
              <div className="flex flex-wrap gap-2">
                {PRESET_EXAMPLES.map((item, idx) => (
                  <button
                    key={idx}
                    type="button"
                    onClick={() => handlePresetClick(item.text)}
                    className={`text-xs font-semibold px-3 py-1.5 rounded-xl border transition cursor-pointer ${
                      item.type === "non-offensive"
                        ? "bg-emerald-50/80 hover:bg-emerald-100 text-emerald-800 border-emerald-200"
                        : "bg-rose-50/80 hover:bg-rose-100 text-rose-800 border-rose-200"
                    }`}
                  >
                    {item.label}
                  </button>
                ))}
              </div>
            </div>
          </section>

          {/* Kolom Kanan: Pedoman Etika Bermedia Sosial Anak (Komdigi) */}
          <aside className="lg:col-span-5 bg-gradient-to-b from-blue-50/90 to-cyan-50/60 rounded-3xl border border-blue-200/80 p-6 space-y-4">
            <div className="flex items-center gap-2.5 text-blue-950 font-extrabold text-base">
              <Lightbulb className="w-5 h-5 text-amber-500 shrink-0" />
              Pedoman Etika Bermedia Sosial Anak (Komdigi)
            </div>
            <p className="text-xs text-slate-600 leading-relaxed">
              Jadilah <strong>Pahlawan Ruang Digital</strong> dengan menerapkan
              etika berkomunikasi di internet setiap hari:
            </p>
            <ul className="space-y-3 text-sm text-slate-800">
              <li className="flex items-start gap-3 bg-white/90 p-3.5 rounded-2xl border border-blue-100 shadow-sm">
                <span className="w-6 h-6 rounded-full bg-blue-700 text-white font-bold text-xs flex items-center justify-center shrink-0 mt-0.5">
                  1
                </span>
                <div>
                  <strong className="text-blue-950">
                    Stop Cyberbullying di Kolom Komentar
                  </strong>
                  <p className="text-xs text-slate-600 mt-0.5">
                    Jangan mengejek fisik (<em>body shaming</em>), merendahkan
                    karya teman, atau melontarkan makian kasar.
                  </p>
                </div>
              </li>
              <li className="flex items-start gap-3 bg-white/90 p-3.5 rounded-2xl border border-blue-100 shadow-sm">
                <span className="w-6 h-6 rounded-full bg-blue-700 text-white font-bold text-xs flex items-center justify-center shrink-0 mt-0.5">
                  2
                </span>
                <div>
                  <strong className="text-blue-950">
                    Sportif Saat Bermain Game Online
                  </strong>
                  <p className="text-xs text-slate-600 mt-0.5">
                    Menang atau kalah adalah hal biasa. Hindari mengumpat di
                    kolom <em>chat</em> dan tetaplah menyemangati teman satu tim.
                  </p>
                </div>
              </li>
              <li className="flex items-start gap-3 bg-white/90 p-3.5 rounded-2xl border border-blue-100 shadow-sm">
                <span className="w-6 h-6 rounded-full bg-blue-700 text-white font-bold text-xs flex items-center justify-center shrink-0 mt-0.5">
                  3
                </span>
                <div>
                  <strong className="text-blue-950">
                    Jaga Jejak Digital Positif
                  </strong>
                  <p className="text-xs text-slate-600 mt-0.5">
                    Ingat bahwa tulisan di internet dapat disimpan (
                    <em>screenshot</em>). Biasakan kata{" "}
                    <strong>&ldquo;Tolong&rdquo;</strong>,{" "}
                    <strong>&ldquo;Maaf&rdquo;</strong>, dan{" "}
                    <strong>&ldquo;Terima Kasih&rdquo;</strong>.
                  </p>
                </div>
              </li>
            </ul>
          </aside>
        </div>

        {/* ================= HASIL DETEKSI KALIMAT AI ================= */}
        <div aria-live="polite">
          {result && (
            <section
              className={`rounded-3xl border-2 p-6 sm:p-8 shadow-md transition-all space-y-6 ${
                result.is_offensive
                  ? "bg-rose-50/60 border-rose-300"
                  : "bg-emerald-50/60 border-emerald-300"
              }`}
            >
              {/* Baris Atas: Label Prediksi & Confidence Score */}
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
                        {result.label}
                      </span>
                      <span
                        className={`text-xs font-bold px-2.5 py-1 rounded-full ${
                          result.risk_level === "Tinggi"
                            ? "bg-rose-600 text-white"
                            : result.risk_level === "Perlu Perhatian"
                            ? "bg-amber-500 text-white"
                            : "bg-emerald-600 text-white"
                        }`}
                      >
                        Status Etika:{" "}
                        {result.is_offensive
                          ? `Perlu Diperbaiki (${result.risk_level})`
                          : "Layak Kirim (Aman)"}
                      </span>
                    </div>
                    <h3
                      className={`text-xl sm:text-2xl font-extrabold mt-1.5 ${
                        result.is_offensive
                          ? "text-rose-950"
                          : "text-emerald-950"
                      }`}
                    >
                      {result.label_id}
                    </h3>
                  </div>
                </div>

                {/* Kotak Distribusi Probabilitas Model GRU */}
                <div className="bg-white rounded-2xl p-4 border border-slate-200/80 min-w-[240px] shadow-sm space-y-2">
                  <div className="flex items-center justify-between text-xs font-bold text-slate-500">
                    <span>Keyakinan Prediksi AI</span>
                    <span
                      className={
                        result.is_offensive
                          ? "text-rose-600"
                          : "text-emerald-600"
                      }
                    >
                      {result.confidence_percent ??
                        Math.round(result.confidence * 100)}
                      %
                    </span>
                  </div>
                  <div className="w-full h-3 bg-emerald-100 rounded-full overflow-hidden flex">
                    <div
                      className="h-full bg-rose-500 transition-all duration-500"
                      style={{ width: `${offensivePct}%` }}
                      title={`Probabilitas Offensive: ${offensivePct}%`}
                    />
                    <div
                      className="h-full bg-emerald-500 transition-all duration-500"
                      style={{ width: `${nonOffensivePct}%` }}
                      title={`Probabilitas Non-Offensive: ${nonOffensivePct}%`}
                    />
                  </div>
                  <div className="flex items-center justify-between text-[11px] font-semibold">
                    <span className="text-rose-700">
                      Offensive: {offensivePct}%
                    </span>
                    <span className="text-emerald-700">
                      Sopan: {nonOffensivePct}%
                    </span>
                  </div>
                </div>
              </div>

              {/* Kalimat yang Diperiksa */}
              <div className="bg-white rounded-2xl p-4 sm:p-5 border border-slate-200/80 space-y-2">
                <p className="text-xs font-bold uppercase tracking-wider text-slate-400">
                  Kalimat yang Diperiksa:
                </p>
                <p
                  className={`text-lg leading-relaxed font-medium ${
                    result.is_offensive ? "text-rose-950" : "text-emerald-950"
                  }`}
                >
                  &ldquo;{result.text}&rdquo;
                </p>
              </div>

              {/* Pesan Etika Komdigi & Refleksi Diri Anak */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <div className="bg-white rounded-2xl p-5 border border-slate-200/80 space-y-2">
                  <div className="flex items-center gap-2 font-extrabold text-slate-900 text-sm">
                    {result.is_offensive ? (
                      <Frown className="w-5 h-5 text-rose-500" />
                    ) : (
                      <Smile className="w-5 h-5 text-emerald-500" />
                    )}
                    Pesan Etika Bermedia Sosial (Komdigi)
                  </div>
                  <p className="text-sm text-slate-700 leading-relaxed">
                    {result.educational_tip}
                  </p>
                </div>

                <div className="bg-blue-50/90 rounded-2xl p-5 border border-blue-200 space-y-2.5">
                  <div className="flex items-center gap-2 text-sm font-extrabold text-blue-950">
                    <CheckCircle2 className="w-4 h-4 text-blue-600" />
                    {result.is_offensive
                      ? "Cek Dulu Sebelum Mengirim Komentar:"
                      : "Apresiasi Warga Digital Hebat:"}
                  </div>
                  <ul className="space-y-1.5 text-xs text-blue-950/90 list-disc pl-4">
                    {(result.reflection_questions || []).map((q, idx) => (
                      <li key={idx} className="leading-relaxed">
                        {q}
                      </li>
                    ))}
                  </ul>
                </div>
              </div>

              {/* Ringkasan Teknis Model Deep Learning */}
              <div className="bg-white/80 rounded-2xl px-4 py-3.5 border border-slate-200/70 flex flex-wrap items-center justify-between gap-3 text-xs text-slate-600">
                <span className="font-bold text-slate-700 flex items-center gap-1.5">
                  <Cpu className="w-4 h-4 text-blue-600" />
                  Detail Prediksi Model Deep Learning (
                  {modelMeta.model_name || "Bi-GRU"} —{" "}
                  {result.keras_model_name ||
                    modelMeta.keras_model_name ||
                    "Hybrid_BiGRU_FastText"}
                  ):
                </span>
                <div className="flex flex-wrap gap-3 sm:gap-4">
                  <span>
                    Model:{" "}
                    <strong>
                      {result.model_breakdown?.model_file ||
                        modelMeta.model_file}
                    </strong>
                  </span>
                  <span>
                    Max Len:{" "}
                    <strong>{result.max_len ?? modelMeta.max_len ?? 64}</strong>
                  </span>
                  <span>
                    Teks Bersih:{" "}
                    <strong className="italic">
                      &ldquo;{result.clean_text || "-"}&rdquo;
                    </strong>
                  </span>
                  <span>
                    Token Dikenali:{" "}
                    <strong>
                      {result.recognized_tokens ?? result.word_count ?? 0}/
                      {result.word_count ?? 0} kata
                    </strong>
                  </span>
                  <span>
                    Threshold Aktif:{" "}
                    <strong>
                      {result.threshold ?? modelMeta.threshold ?? 0.55}
                      {result.threshold_mode ? ` (${result.threshold_mode})` : ""}
                    </strong>
                  </span>
                  <span>
                    Confidence: <strong>{result.confidence}</strong>
                  </span>
                </div>
              </div>
            </section>
          )}
        </div>

        {/* Kartu Ringkas Literasi Etika Digital Anak */}
        <section className="grid grid-cols-1 md:grid-cols-3 gap-5 pt-2">
          <div className="bg-white rounded-3xl p-5 border border-blue-100 shadow-sm space-y-2">
            <div className="w-10 h-10 rounded-xl bg-blue-50 text-blue-700 flex items-center justify-center">
              <MessageSquareHeart className="w-5 h-5" />
            </div>
            <h3 className="text-base font-extrabold text-blue-950">
              Santun Berkomentar
            </h3>
            <p className="text-xs text-slate-600 leading-relaxed">
              Di balik layar gawai ada teman yang memiliki perasaan. Berikan
              komentar yang menyemangati, bukan menjatuhkan mental.
            </p>
          </div>

          <div className="bg-white rounded-3xl p-5 border border-blue-100 shadow-sm space-y-2">
            <div className="w-10 h-10 rounded-xl bg-cyan-50 text-cyan-700 flex items-center justify-center">
              <Users className="w-5 h-5" />
            </div>
            <h3 className="text-base font-extrabold text-blue-950">
              Cegah Perundungan Siber
            </h3>
            <p className="text-xs text-slate-600 leading-relaxed">
              Jangan ikut-ikutan mengejek atau menyebarkan komentar kebencian di
              grup sekolah maupun media sosial.
            </p>
          </div>

          <div className="bg-white rounded-3xl p-5 border border-blue-100 shadow-sm space-y-2">
            <div className="w-10 h-10 rounded-xl bg-amber-50 text-amber-700 flex items-center justify-center">
              <Lock className="w-5 h-5" />
            </div>
            <h3 className="text-base font-extrabold text-blue-950">
              Internet Aman untuk Anak
            </h3>
            <p className="text-xs text-slate-600 leading-relaxed">
              Laporkan kepada orang tua atau guru jika kamu menerima pesan kasar
              atau ancaman saat menggunakan media sosial.
            </p>
          </div>
        </section>

        {/* Riwayat Pemeriksaan Kalimat Sesi Ini */}
        {history.length > 0 && (
          <section className="bg-white rounded-3xl border border-slate-200/80 p-6 space-y-4">
            <div className="flex items-center justify-between">
              <h3 className="text-base font-extrabold text-blue-950 flex items-center gap-2">
                <History className="w-5 h-5 text-blue-600" />
                Riwayat Pemeriksaan Kalimat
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
                  className="p-3.5 rounded-2xl border border-slate-200 hover:border-blue-300 cursor-pointer transition flex items-start justify-between gap-3 bg-slate-50/50"
                >
                  <div className="space-y-1">
                    <p className="text-sm font-medium text-slate-800 line-clamp-1">
                      &ldquo;{item.text}&rdquo;
                    </p>
                    <p className="text-xs text-slate-500">
                      Probabilitas Offensive: {item.offensive_probability}%
                    </p>
                  </div>
                  <span
                    className={`text-[11px] font-bold px-2.5 py-1 rounded-full shrink-0 ${
                      item.is_offensive
                        ? "bg-rose-100 text-rose-800"
                        : "bg-emerald-100 text-emerald-800"
                    }`}
                  >
                    {item.label}
                  </span>
                </div>
              ))}
            </div>
          </section>
        )}
      </main>

      {/* Footer Resmi Komdigi */}
      <footer className="bg-blue-950 text-blue-100 border-t border-blue-900 py-6 mt-12">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 flex flex-wrap items-center justify-between gap-4 text-xs">
          <div className="flex items-center gap-2.5 font-semibold text-white">
            <Globe className="w-4 h-4 text-cyan-400" />
            <span>
              Kementerian Komunikasi dan Digital Republik Indonesia (Komdigi) —
              Edukasi Etika Bermedia Sosial Anak
            </span>
          </div>
          <p className="text-blue-300">
            Sistem Deteksi Bahasa Ofensif Berbasis{" "}
            {modelMeta.keras_model_name || "Hybrid_BiGRU_FastText"} (Max Len{" "}
            {modelMeta.max_len || 64} | Threshold{" "}
            {modelMeta.threshold_normal ?? 0.55} /{" "}
            {modelMeta.threshold_short ?? 0.82})
          </p>
        </div>
      </footer>
    </div>
  );
}
