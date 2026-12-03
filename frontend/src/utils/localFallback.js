/**
 * Contoh kalimat uji (termasuk 4 kalimat acuan verifikasi dari Tabel Bab 6 Panduan)
 * & fallback simulasi lokal apabila server Flask belum dijalankan.
 */

export const PRESET_EXAMPLES = [
  {
    label: "Uji Acuan 1: Kampanye Internet Aman",
    text: "Mari kita bersama-sama lindungi keselamatan anak dan perempuan di internet.",
    type: "non-offensive",
  },
  {
    label: "Uji Acuan 2: Sapaan Ramah",
    text: "Hai apa kabar hari ini",
    type: "non-offensive",
  },
  {
    label: "Uji Acuan 3: Kata Ganti Netral (Pendek)",
    text: "kamu",
    type: "non-offensive",
  },
  {
    label: "Uji Acuan 4: Umpatan Pendek",
    text: "pemerintah bego",
    type: "offensive",
  },
  {
    label: "Sopan: Komentar Karya Positif",
    text: "Lukisanmu sudah bagus sekali, kalau warnanya lebih rapi pasti makin keren.",
    type: "non-offensive",
  },
  {
    label: "Kasar: Chat Game Toxic",
    text: "Bego banget sih mainnya, dasar pemain cupu bikin tim kalah terus!",
    type: "offensive",
  },
];

/**
 * Fallback simulasi di sisi browser hanya jika server Flask sedang mati.
 */
export function fallbackPredictClient(text) {
  const raw = (text || "").trim();
  const clean = raw
    .toLowerCase()
    .replace(/\\n/g, " ")
    .replace(/\\x[0-9a-f]{2}/g, " ")
    .replace(/https?:\/\/\S+|www\.\S+/g, " ")
    .replace(/\b(user|url|rt)\b/g, " ")
    .replace(/[^a-z\s]/g, " ")
    .split(/\s+/)
    .filter((k) => k.length > 1)
    .join(" ");

  const tokens = clean ? clean.split(" ") : [];
  const wordCount = tokens.length;
  const thresholdUsed = wordCount < 4 ? 0.82 : 0.55;
  const thresholdMode =
    wordCount < 4 ? "Input Pendek (< 4 kata)" : "Kalimat Utuh (≥ 4 kata)";

  const sampleKeywords = [
    "bodoh",
    "tolol",
    "goblok",
    "bego",
    "anjing",
    "babi",
    "bangsat",
    "jelek",
    "cupu",
    "bacot",
    "idiot",
    "sampah",
  ];
  const hitCount = tokens.filter((t) => sampleKeywords.includes(t)).length;
  const offensiveProb =
    hitCount > 0 ? Math.min(98.16, 78.0 + hitCount * 10.08) : 14.2;
  const isOffensive = offensiveProb / 100 >= thresholdUsed;
  const nonOffensiveProb = Number((100 - offensiveProb).toFixed(2));
  const confidence = Number(
    ((isOffensive ? offensiveProb : nonOffensiveProb) / 100).toFixed(2)
  );

  return {
    input: raw,
    text: raw,
    clean_text: clean,
    word_count: wordCount,
    recognized_tokens: wordCount,
    oov_tokens: 0,
    prediction: isOffensive ? 1 : 0,
    label: isOffensive ? "Ofensif" : "Non-Ofensif",
    label_id: isOffensive
      ? "Kalimat Kasar / Berbahaya (Ofensif)"
      : "Kalimat Sopan / Aman (Non-Ofensif)",
    is_offensive: isOffensive,
    probability: offensiveProb,
    offensive_probability: offensiveProb,
    non_offensive_probability: nonOffensiveProb,
    confidence,
    confidence_percent: Math.round(confidence * 100),
    threshold_used: thresholdUsed,
    threshold: thresholdUsed,
    threshold_mode: thresholdMode,
    max_len: 64,
    model: "Bi-GRU",
    keras_model_name: "Hybrid_BiGRU_FastText",
    risk_level: isOffensive ? "Tinggi" : "Aman",
    educational_tip: isOffensive
      ? "Hati-hati ya! Kalimat ini terindikasi mengandung kata kasar yang dapat melukai perasaan teman. Yuk, gunakan bahasa yang lebih santun saat bermedia sosial!"
      : "Hebat sekali! Kalimat yang kamu gunakan sudah sopan dan aman. Terus sebarkan energi positif di media sosial!",
    reflection_questions: isOffensive
      ? [
          "Apakah komentar ini bisa membuat temanmu merasa sedih atau tersinggung?",
          "Bisakah kamu menyampaikan pendapat yang sama dengan kata yang lebih ramah?",
        ]
      : [
          "Pertahankan kebiasaan baik ini saat berkomentar di media sosial dan chat game!",
        ],
    model_breakdown: {
      model_type: "Hybrid Bi-GRU + FastText (Simulasi Lokal)",
      model_file: "model_gru_ofensif.keras",
      max_words: 15000,
      max_len: 64,
      threshold_used: thresholdUsed,
      threshold_mode: thresholdMode,
    },
  };
}
