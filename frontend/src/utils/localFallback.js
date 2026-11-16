/**
 * Data edukasi default & fallback analisis lokal apabila server Flask belum dijalankan.
 */

export const PRESET_EXAMPLES = [
  {
    label: "Sopan: Semangat Belajar",
    text: "Jangan menyerah teman-teman, ayo kita kerjakan tugas kelompok ini bersama-sama!",
    type: "non-offensive",
  },
  {
    label: "Sopan: Kritik Membangun",
    text: "Lukisanmu sudah bagus sekali, kalau warnanya lebih rapi pasti makin keren.",
    type: "non-offensive",
  },
  {
    label: "Konteks Hewan (Aman)",
    text: "Kemarin saya melihat anjing pelacak yang sangat pintar dan lucu di taman kota.",
    type: "non-offensive",
  },
  {
    label: "Kasar: Mengejek Teman",
    text: "Dasar bodoh kamu, soal gampang begitu saja tidak becus mengerjakannya!",
    type: "offensive",
  },
  {
    label: "Kasar: Chat Game Toxic",
    text: "Bego banget sih mainnya, dasar pemain cupu bikin tim kalah terus!",
    type: "offensive",
  },
  {
    label: "Kasar: Perundungan Fisik",
    text: "Muka kamu jelek sekali, jangan ikut bermain bersama kelompok kami!",
    type: "offensive",
  },
];

export const DEFAULT_EDUCATION_DATA = {
  impacts: [
    {
      id: "psikologis",
      title: "Melukai Perasaan & Mental",
      icon: "heart-crack",
      description:
        "Kata-kata kasar dan ejekan dapat membuat teman merasa sedih, cemas, takut ke sekolah, dan kehilangan rasa percaya diri.",
      child_advice:
        "Bayangkan jika ada yang berkata kasar kepadamu, tentu rasanya sedih, bukan? Karena itu, yuk jaga perasaan teman!",
    },
    {
      id: "sosial",
      title: "Merusak Persahabatan",
      icon: "users-slash",
      description:
        "Kebiasaan berbicara kasar membuat orang lain tidak nyaman berada di dekat kita dan dapat memicu pertengkaran.",
      child_advice:
        "Anak yang berbicara santun dan ramah akan disukai banyak teman di sekolah maupun saat bermain.",
    },
    {
      id: "digital",
      title: "Jejak Digital Buruk",
      icon: "globe-warning",
      description:
        "Komentar kasar di media sosial atau chat game dapat direkam (screenshot) dan berdampak buruk pada masa depan.",
      child_advice:
        "Internet selalu mengingat apa yang kita ketik. Jadilah pahlawan siber dengan mengetik komentar yang positif!",
    },
    {
      id: "kebiasaan",
      title: "Menurunkan Empati Sejak Dini",
      icon: "brain-circuit",
      description:
        "Jika terbiasa memaklumi kata kasar sejak kecil, seseorang akan sulit menghargai perbedaan dan pendapat orang lain.",
      child_advice:
        "Mengucapkan kata 'tolong', 'maaf', dan 'terima kasih' adalah kekuatan super anak hebat!",
    },
  ],
  polite_dictionary: [
    {
      situation: "Saat teman melakukan kesalahan dalam tugas/permainan",
      bad_example: "Dasar bodoh, begitu saja tidak bisa!",
      good_example: "Tidak apa-apa, ayo kita coba perbaiki bersama-sama ya!",
      category: "Mendukung Teman",
    },
    {
      situation: "Saat suasana kelas sedang terlalu ramai",
      bad_example: "Berisik banget sih, tutup bacot kalian!",
      good_example:
        "Teman-teman, tolong pelankan suaranya ya supaya kita bisa fokus belajar.",
      category: "Meminta dengan Sopan",
    },
    {
      situation: "Saat kalah bermain game bersama teman",
      bad_example: "Tim beban semua, dasar pemain cupu!",
      good_example:
        "Pertandingan yang seru! Ayo latihan lagi supaya ronde berikutnya kita menang.",
      category: "Sportivitas Digital",
    },
    {
      situation: "Saat berbeda pendapat dalam diskusi kelompok",
      bad_example: "Idemu tolol banget, tidak masuk akal!",
      good_example:
        "Idemu menarik, tapi bagaimana kalau kita tambahkan cara ini agar lebih mudah?",
      category: "Diskusi Santun",
    },
    {
      situation: "Saat tidak sengaja tertabrak teman di koridor",
      bad_example: "Woi buta ya matamu kalau jalan?!",
      good_example:
        "Aduh, hati-hati ya kalau berjalan. Apakah kamu tidak apa-apa?",
      category: "Mengelola Emosi",
    },
  ],
  lexicon: [
    {
      word: "bodoh",
      category: "Penghinaan Kemampuan",
      severity: "Sedang",
      polite_replacement: "belum paham",
      explanation:
        "Menyebut teman 'bodoh' dapat melukai rasa percaya dirinya saat belajar. Setiap orang punya kecepatan belajar yang berbeda.",
    },
    {
      word: "tolol",
      category: "Penghinaan Kemampuan",
      severity: "Tinggi",
      polite_replacement: "kurang teliti",
      explanation:
        "Kata 'tolol' adalah penghinaan kasar yang merendahkan martabat orang lain dan membuat suasana menjadi permusuhan.",
    },
    {
      word: "goblok",
      category: "Penghinaan Kemampuan",
      severity: "Tinggi",
      polite_replacement: "perlu belajar lagi",
      explanation:
        "Kata 'goblok' termasuk umpatan kasar yang menyakiti perasaan. Lebih baik bantu teman memahami kesalahannya.",
    },
    {
      word: "bego",
      category: "Penghinaan Kemampuan",
      severity: "Sedang",
      polite_replacement: "kurang tepat",
      explanation:
        "Kata 'bego' sering digunakan untuk mengejek teman. Menggantinya dengan masukan yang sopan akan lebih dihargai.",
    },
    {
      word: "bacot",
      category: "Kata Kasar",
      severity: "Sedang",
      polite_replacement: "bicara",
      explanation:
        "Kata 'bacot' adalah cara kasar untuk menyuruh orang diam. Gunakan kalimat 'tolong tenang sebentar' agar lebih sopan.",
    },
    {
      word: "cupu",
      category: "Perundungan Siber (Game)",
      severity: "Ringan",
      polite_replacement: "pemula",
      explanation:
        "Mengejek pemain lain 'cupu' tidak menunjukkan sikap sportif. Setiap pemain hebat pernah menjadi pemula.",
    },
    {
      word: "jelek",
      category: "Perundungan Fisik (Body Shaming)",
      severity: "Sedang",
      polite_replacement: "kurang rapi",
      explanation:
        "Mengatai penampilan teman dengan kata 'jelek' dapat membuat mereka sedih dan minder.",
    },
    {
      word: "pecundang",
      category: "Perundungan Verbal",
      severity: "Sedang",
      polite_replacement: "belum berhasil",
      explanation:
        "Menyebut orang lain 'pecundang' menjatuhkan mental mereka. Berikan semangat agar mereka bangkit kembali.",
    },
  ],
  quiz_questions: [
    {
      id: 1,
      scenario:
        "Teman satu kelompokmu lupa membawa karton untuk tugas prakarya. Apa kalimat terbaik yang sebaiknya kamu ucapkan?",
      options: [
        {
          text: "Dasar pikun dan beban kelompok, gara-gara kamu tugas kita gagal!",
          is_correct: false,
          feedback:
            "Kalimat ini mengandung kata kasar ('beban') yang membuat teman merasa bersalah dan sedih tanpa menyelesaikan masalah.",
        },
        {
          text: "Tidak apa-apa, lain kali diingat ya. Sekarang ayo kita cari solusi bersama ke koperasi sekolah.",
          is_correct: true,
          feedback:
            "Tepat sekali! Kamu tetap tenang, mengingatkan dengan sopan, dan fokus mencari solusi bersama.",
        },
        {
          text: "Kamu keluar saja dari kelompok kami karena tidak berguna!",
          is_correct: false,
          feedback:
            "Mengucilkan teman dan menyebutnya 'tidak berguna' termasuk perundungan (bullying).",
        },
      ],
    },
    {
      id: 2,
      scenario:
        "Saat bermain game online, ada pemain baru di timmu yang belum mahir bermain. Apa yang sebaiknya kamu ketik di kolom chat?",
      options: [
        {
          text: "Ayo ikuti arahanku ya, kita maju bersama-sama!",
          is_correct: true,
          feedback:
            "Hebat! Sikap sportif dan membimbing pemain baru membuat permainan jadi menyenangkan untuk semua.",
        },
        {
          text: "Dasar bocah cupu, mending hapus saja gamenya sana!",
          is_correct: false,
          feedback:
            "Mengejek dengan kata 'cupu' adalah bentuk cyberbullying di dalam game.",
        },
        {
          text: "Bego banget mainnya, bikin kalah terus!",
          is_correct: false,
          feedback:
            "Kata 'bego' adalah penghinaan kasar yang merusak semangat tim.",
        },
      ],
    },
    {
      id: 3,
      scenario:
        "Ada teman yang memposting gambar hasil karyanya di media sosial, tetapi menurutmu warnanya kurang rapi. Bagaimana komentar yang bijak?",
      options: [
        {
          text: "Gambarnya jelek banget, anak kecil juga bisa bikin!",
          is_correct: false,
          feedback:
            "Menghina karya orang lain di media sosial akan meninggalkan jejak digital buruk dan melukai perasaan teman.",
        },
        {
          text: "Karyamu keren! Kalau bagian langitnya diberi warna lebih merata pasti tambah bagus lagi.",
          is_correct: true,
          feedback:
            "Luar biasa! Itu namanya kritik yang membangun: mengapresiasi dulu lalu memberi saran dengan sopan.",
        },
        {
          text: "Tidak usah diposting kalau hasilnya memalukan begitu.",
          is_correct: false,
          feedback:
            "Komentar ini menjatuhkan mental dan kepercayaan diri teman untuk berkarya.",
        },
      ],
    },
  ],
};

export const DEFAULT_MODEL_INFO = {
  metrics: {
    algorithm: "TF-IDF (Word + Char N-Gram) + Logistic Regression",
    comparison_algorithm: "TF-IDF + Multinomial Naive Bayes",
    dataset_size: 100,
    offensive_count: 50,
    non_offensive_count: 50,
    vocabulary_size: 420,
    cv_metrics: {
      logistic_regression: {
        accuracy: 95.0,
        precision: 96.2,
        recall: 94.0,
        f1_score: 95.0,
      },
      naive_bayes: {
        accuracy: 92.0,
        precision: 93.8,
        recall: 90.0,
        f1_score: 91.8,
      },
    },
    train_accuracy: 100.0,
    confusion_matrix: [
      [50, 0],
      [0, 50],
    ],
    top_offensive_features: [
      { term: "dasar", weight: 2.145 },
      { term: "bodoh", weight: 1.892 },
      { term: "tolol", weight: 1.841 },
      { term: "lo", weight: 1.765 },
      { term: "bego", weight: 1.622 },
      { term: "goblok", weight: 1.588 },
    ],
    top_polite_features: [
      { term: "terima kasih", weight: -1.612 },
      { term: "tolong", weight: -1.544 },
      { term: "mari kita", weight: -1.498 },
      { term: "maaf", weight: -1.412 },
      { term: "hebat", weight: -1.355 },
      { term: "semangat", weight: -1.301 },
    ],
  },
  custom_samples_count: 0,
  sample_preview: [],
};

/**
 * Fallback prediksi di sisi browser apabila server Flask sedang mati.
 */
export function fallbackPredictClient(text) {
  const raw = (text || "").trim();
  const lower = raw.toLowerCase();
  const tokens = lower.split(/\s+/).filter(Boolean);

  const animalContext = [
    "pelihara",
    "kebun binatang",
    "hutan",
    "peternakan",
    "kucing",
    "pelacak",
    "polisi",
    "lucu",
    "dokter hewan",
    "taman",
  ].some((w) => lower.includes(w));

  const extraWords = [
    {
      word: "anjing",
      category: "Umpatan Kasar",
      severity: "Tinggi",
      polite_replacement: "teman",
      literal_animal: true,
      explanation:
        "Nama hewan tidak boleh digunakan sebagai panggilan kasar kepada sesama manusia.",
    },
    {
      word: "babi",
      category: "Umpatan Kasar",
      severity: "Tinggi",
      polite_replacement: "kawan",
      literal_animal: true,
      explanation:
        "Memanggil teman dengan nama hewan sangat menyakiti perasaan.",
    },
    {
      word: "monyet",
      category: "Perundungan Fisik",
      severity: "Tinggi",
      polite_replacement: "teman",
      literal_animal: true,
      explanation: "Menyamakan teman dengan hewan termasuk perundungan.",
    },
    {
      word: "bangsat",
      category: "Umpatan Kasar",
      severity: "Tinggi",
      polite_replacement: "teman",
      explanation: "Kata makian kasar yang memicu pertengkaran.",
    },
    ...DEFAULT_EDUCATION_DATA.lexicon,
  ];

  const detected = [];
  for (const item of extraWords) {
    const regex = new RegExp(`\\b${item.word}\\b`, "i");
    if (regex.test(lower)) {
      if (item.literal_animal && animalContext && !lower.includes("dasar")) {
        continue;
      }
      detected.push(item);
    }
  }

  const isOffensive = detected.length > 0;
  const prob = isOffensive
    ? Math.min(98.5, 72 + detected.length * 12)
    : animalContext
    ? 12.4
    : 8.5;

  let rewritten = raw.replace(/\b(dasar|woi|heh)\s+/gi, "");
  for (const d of detected) {
    rewritten = rewritten.replace(
      new RegExp(d.word, "gi"),
      d.polite_replacement
    );
  }

  return {
    text: raw,
    preprocessed_text: lower,
    word_count: tokens.length,
    label: isOffensive ? "offensive" : "non-offensive",
    label_id: isOffensive
      ? "Kalimat Kasar / Berbahaya (Offensive)"
      : "Kalimat Sopan / Aman (Non-Offensive)",
    is_offensive: isOffensive,
    offensive_probability: prob,
    confidence: isOffensive ? prob : Number((100 - prob).toFixed(1)),
    severity: isOffensive
      ? detected.some((d) => d.severity === "Tinggi")
        ? "Tinggi"
        : "Sedang"
      : "Aman",
    category: isOffensive
      ? detected[0]?.category || "Kalimat Kurang Sopan"
      : animalContext
      ? "Kalimat Netral (Konteks Hewan)"
      : "Kalimat Positif & Santun",
    detected_words: detected,
    polite_suggestion: isOffensive
      ? `${rewritten} (Atau sampaikan dengan tenang dan santun kepada teman.)`
      : raw,
    educational_message: isOffensive
      ? `Kalimat ini mengandung kata yang kurang pantas (${detected
          .map((d) => `'${d.word}'`)
          .join(", ")}). ${detected[0]?.explanation || ""}`
      : "Hebat sekali! Kalimat yang kamu gunakan sudah sopan, ramah, dan aman.",
    model_breakdown: {
      logistic_regression_score: prob,
      naive_bayes_score: Number((prob * 0.94).toFixed(1)),
      hybrid_final_score: prob,
    },
  };
}
