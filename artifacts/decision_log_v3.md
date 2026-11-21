# DECISION LOG — Adikara 2026 (Prediksi Likes)

Semua angka diverifikasi dari eksekusi skrip (fold beku, data asli). Fold beku: `artifacts/folds.csv`.
Hash file lama `eeb9b9b7…` hanya cocok bila CSV ditulis dengan line ending CRLF; isi fold identik (baseline
per-fold persis 2,33586 ± 0,00279 di Linux). Notebook v2 memakai hash **isi** `id→fold`
(`4b354da2…`), tidak bergantung line ending/versi pandas.

---

## FASE 0 — Rantai Metrik → Loss → Transform (DIKUNCI)

| Keputusan | Nilai | Alasan |
|---|---|---|
| Metrik | RMSLE (lower better) | platform: "Diurutkan berdasarkan RMSLE" |
| Loss | MSE pada `log1p(y)` | RMSLE ≡ RMSE di ruang log1p |
| Transform target | `log1p` (wajib), inverse `expm1` | bagian definisi metrik |
| Objective GBDT | `regression` (L2) di target `log1p` | selaras metrik; BUKAN `mae` |
| Clip prediksi | `[0, max_train=47952]` lalu `expm1` | cegah log1p(pred<-1) dan ekstrapolasi |
| Loss alternatif | pseudo-Huber di ruang log1p | hanya jika L2 terbukti sensitif noise |

Bukti kenapa transform ini bukan pilihan: baseline konstanta terbaik **expm1(mean log1p) = 49,23**
memberi RMSLE **2,33586**, sedangkan mean di skala asli (175,1) memberi **2,65145** dan median
(156) memberi **2,59908**. Objek optimum RMSLE adalah mean di ruang log, bukan statistik skala asli.

---

## FASE 1 — Audit Target

| Temuan | Angka | Keputusan |
|---|---|---|
| `likes` bertipe string, 396 nilai kotor | pola `"126 likes"`, `"0 score"`, `"140 pts"` | ambil angka pertama via regex |
| Target negatif | **25 baris = `-99`** (sentinel) | dibuang dari training (bukan di-clip ke 0) |
| Target nol | **6.714 (25,66%)** | sah, `log1p(0)=0`; bukan missing |
| Distribusi | median 156, p99 453, max 47.952, skew 42,06, kurtosis 1.929 | ekor sangat berat, tapi RMSLE meredam |
| `log1p(target)` | mean 3,9165; std 2,3359; skew −1,018 | dipakai sebagai y training |
| Duplikat fitur identik dengan target beda | **0 grup** | noise floor dari duplikat-fitur tidak terukur |
| Duplikat `text` | 204 grup; std within-group (log1p) median **0,0072** | teks sangat deterministik → TF-IDF/transformer wajib |
| ID overlap train/test | 0 | aman |
| Duplikat teks lintas train/test | 224 baris | sinyal tambahan, bukan leakage ID |

### Kualitas kolom kategorikal (semua diperbaiki)
- `media_type`: ada varian `"foto"` (132), `"vidio"` (66), `"carousell"` (26), spasi ganda,
  NBSP, dan tab. → normalisasi unicode-whitespace + lowercase + pemetaan sinonim.
- `client_device`: ada `"Andorid"` (199), `"Web-App"` (35), varian spasi/tab. → normalisasi sama.
- `post_date` **3 format bercampur**: ISO+tz (21.498), `DD/MM/YYYY HH:MM:SS` (3.093,
  terverifikasi day-first: 2.287 baris punya komponen pertama > 12), Unix epoch detik (1.597).
  → parser tunggal, **0 gagal parse** (sebelumnya 4.690 gagal di train dan 5.746 di test).
- Missing: `text` 39, `media_type` 1.178, `client_device` 916 — **hanya di train, tidak ada di test**
  → dijadikan kategori `"missing"` (missingness itu sendiri adalah sinyal).

### Baseline (5-fold, fold beku)
| Baseline | CV RMSLE |
|---|---|
| mean skala asli (175,11) | 2,65145 ± 0,00612 |
| median skala asli (156) | 2,59908 ± 0,00409 |
| **expm1(mean log1p) = 49,23** | **2,33586 ± 0,00279** ← titik nol |
| kontrak GroupKFold(username) diagnostik | 2,33244 ± 0,23189 |

---

## FASE 2 — EDA target-first + adversarial

### Sinyal kuat (semua layak jadi fitur)
1. **Username** = sinyal terkuat. Between-user variance ≈ **26,3%** dari total varian log1p.
   Contoh: `@StreamFlixID` log1p-mean 5,66 (zero-rate 1,9%) vs `@NusaBelanjaID` 0,86 (zero-rate 82,3%).
2. **`client_device`**: iOS log1p-mean 4,72 (zero-rate 10,6%) vs Android 3,35 (zero-rate 36,3%).
3. **Tahun/tanggal**: zero-rate 2020 ≈ 9,8% vs 2026 ≈ 48,9%; log1p-mean 4,63 → 2,75.
   Tren bulanan 2026 turun sampai 1,82 (tweet muda belum mengumpulkan likes / censoring).
4. **Jumlah hashtag**: 0 hashtag → log1p-mean 3,75; ≥2 hashtag → 5,04 (korelasi 0,144).
5. **Panjang teks**: decile terpendek log1p-mean 3,18 vs decile 254–274 char 4,50.
6. **Jam posting**: 00–05 → zero-rate 35,3% dan log1p-mean 3,41; 11–17 → 4,37.
7. `n_mention` hampir tidak berguna (korelasi −0,046, 26.163/26.163 baris = 0 mention).

### Bug laten yang ditemukan: username tidak case-consistent
`@AuraMobileID` (3.457), `@AURAMOBILEID` (113), `@auramobileid` (175) adalah akun yang sama namun
terpecah 3 entri. Sama untuk `@CineNusantara` / `@cinenusantara` / `@CINENUSANTARA` dan
`@StreamFlixID` / `@streamflixid`. → **normalisasi `username` ke lowercase wajib sebelum encoding.**

### Adversarial validation (LightGBM, 5-fold)
- **AUC = 0,6373** → drift moderat (bukan >0,8), tapi bukan 0,5.
- Penyebab dominan: **`client_device`**. Drop fitur ini → AUC jatuh ke **0,5422** (Δ −0,0951).
  Shift: Android 50,9% → **70,0%**; iOS 36,3% → **20,6%**; `missing` device 3,5% → 0%.
- Drift lain kecil: `days_since_2020` (Δ 0,013), `user_count` (Δ 0,011), teks (Δ 0,008).
- **Konsekuensi**: CV pada distribusi train akan **optimistis** karena iOS (likes tinggi) lebih
  banyak di train. Mitigasi: (a) pertahankan `client_device` sebagai fitur, (b) laporkan juga
  CV pada subsampel yang di-reweight ke distribusi device test, (c) pertimbangkan sample weight.

---

## FASE 3 — Validasi (SELESAI, fold DIBEKUKAN)

- Stratifikasi: `rank(method="first")` → `qcut(q=10)` → `StratifiedKFold(5, shuffle, seed=42)`.
- Bin 0 & 1 seluruhnya nol (2×2.617 baris), bin 2 berisi 56,6% nol → stratifikasi menyeimbangkan
  kelompok zero-inflated secara sempurna (tiap fold 25,6% nol).
- Fold seimbang: tiap fold × bin = 523–524 baris. Tidak ada `qcut` duplicate-edge error.
- Metrik divalidasi terhadap `sqrt(mean_squared_error(log1p(y), log1p(p)))` → identik (1e-12).

---

## FASE 4–5 (v1, SEBELUM audit leakage) — arsip

| Model | Fitur | CV RMSLE |
|---|---|---|
| baseline konstanta (geomean) | none | 2,33586 |
| **Ridge** (TF-IDF word+char + numerik + onehot + target-enc username) | teks+tabular | 1,50159 |
| **LightGBM** (numerik + kategori native + target-enc username) | tabular | 1,39942 |
| **CatBoost** (numerik + kategori native + target-enc username) | tabular | 1,40005 |
| **Blend equal (Ridge+LGBM+CatBoost)** | gabungan | **1,38534** |

- Ridge (alpha=5,0) jadi pembanding dan komponen blend; TF-IDF fit di full-train teks (vocab saja),
  target encoding username out-of-fold (smoothing m=50).
- LightGBM `objective="regression"` (L2 di log1p), CatBoost `loss_function="RMSE"` di log1p —
  keduanya selaras RMSLE.
- Blend equal sudah mengungguli model tunggal terbaik (gain 0,014 > std fold) → dipakai.
- Submission kandidat ditulis: `submission_{ridge,lgb,catboost,blend3}.csv`.

### Pilihan model NLP (dari riset firecrawl, ID kanonik terverifikasi)

- **`indolem/indobertweet-base-uncased`** — IndoBERTweet, Apache-2.0, 1,12 jt download,
  tags `Twitter`+`id`, arXiv 2109.04607. Khusus tweet Indonesia; studi (Springer 2025) mencatat
  IndoBERTweet > IndoBERT Base (+7,52%) untuk tweet Indonesia.
- Alternatif (bukan dipilih): `indobenchmark/indobert-base-p1` (MIT, 30 jt download, korpus umum),
  `indolem/indobert-base-uncased`. IndoBERTweet menang untuk domain media sosial.

### Langkah berikutnya

1. **Submit `submission_blend3.csv`** (CV 1,38534) — kandidat terbaik saat ini.
2. FASE 5c: fine-tune IndoBERTweet (`RUN_TRANSFORMER=True`) di Kaggle GPU → simpan OOF/test,
   upload checkpoint ke repo HF publik.
3. FASE 7: blend weighted (Nelder-Mead/NNLS) Ridge + GBDT + IndoBERTweet di OOF.
4. FASE 6 residual analysis, FASE 8 final fit, FASE 9 submission final, FASE 10 wrap-up.


---

## FASE 4 — Audit leakage (2026-11, SELESAI)

| Temuan | Bukti | Tindakan |
|---|---|---|
| Target encoding username bocor ke CV | uji perturbasi: ubah y fold-valid → TE 100% baris train berubah (maks 1,5355); prior `full_mean` membuat TE baris valid bergantung pada y fold-nya sendiri (maks 1,0001) | TE **nested** per outer-fold (inner-OOF, prior inner-train); uji perturbasi 5/5 fold LULUS |
| Sel "CATAT METRIK" crash di run Kaggle baru | `KeyError: 'experiment'` bila `metrics_summary.csv` belum ada | bootstrap file + helper `log_metric` |
| `cv_std` tercatat 0,0 | klaim "gain > std" tak bisa diverifikasi | semua metrik dicatat overall + mean ± std per-fold |
| Format tanggal | train: komponen1>12 = 2.287, komponen2>12 = 0; test: 524 / 0; jam rata-rata per format 8,44–8,82 | day-first terkonfirmasi di train & test; tidak ada indikasi beda timezone |
| CV meniru test? | user tak dikenal CV 32,77% vs test 31,19%; teks duplikat 3,31% vs 1,66% | StratifiedKFold dipertahankan (bukan GroupKFold) |

Dampak perbaikan TE pada CV kecil (LGBM 1,39942 → 1,40131; CatBoost 1,40005 → 1,40132): bocornya nyata tapi tidak material.

## FASE 5 — Hasil Kaggle leak-free (T4×2, pandas 2.3.3)

| Model | CV overall | per-fold |
|---|---|---|
| Ridge (alpha 5) | 1,49912 | 1,49902 ± 0,01771 |
| LightGBM | 1,40131 | 1,40122 ± 0,01595 |
| CatBoost | 1,40132 | 1,40116 ± 0,02083 |
| Blend3 equal | 1,38490 | 1,38479 ± 0,01710 |
| IndoBERTweet (3 epoch) | 1,56320 | — |
| Blend4 equal | 1,38169 | — |

Catatan: handoff terpisah mencatat IndoBERTweet 1,56822 dan weighted blend 1,37144 dari run lain; angka itu belum saya verifikasi.

## FASE 5–6 — Riset fitur v2 (data asli, fold beku, LightGBM kecuali disebut)

**Diagnosis residual** (LGBM leak-free): 55% error kuadrat berasal dari baris `likes = 0` (25,7% data); likes > 0 rapat
(log1p q10–q90 = 4,78–5,81). Nol **bergerombol dalam waktu per user**: P(nol | posting sebelum & sesudah nol) = 0,805
vs 0,089 bila keduanya > 0 (n besar, seluruh train).

| Eksperimen | CV | vs pembanding | Keputusan |
|---|---|---|---|
| R0 baseline leak-free | 1,40131 | — | — |
| + skor teks nested (Ridge TF-IDF untuk log1p & indikator nol, inner-OOF) | 1,36368 | gain 0,03771, std pasangan 0,01025, 5/5 | **PAKAI** |
| + densitas posting (tanpa label, train+test) | 1,35251 | gain 0,01114, std pasangan 0,00615, 5/5 | **PAKAI** |
| + tetangga-waktu per user dua arah (label train-fold saja) | **1,34392** | gain 0,00862, std pasangan 0,00518, 5/5 | **PAKAI** |
| varian tetangga masa-lalu saja | 1,34954 | dua arah lebih baik 4/5 (gain 0,00565 > 0,00502) | tidak dipakai |
| CatBoost dengan fitur v2 | **1,34090** | — | **PAKAI** |
| Blend NNLS nested (Ridge+LGBM+CB) | **1,33581** | vs CatBoost: lebih baik 5/5, gain 0,005 | lihat aturan SERI |
| jendela label per user 1j–30h | 1,41925 | memburuk 5/5 | TOLAK — berperilaku leave-one-out TE (model "membaca balik" target baris sendiri) |
| tingkat nol global per jendela waktu | 1,39911 | memburuk 2/5 fold vs basis | TOLAK |
| TE zero-rate & mean-positif | 1,38501 | gain 0,0026 < std | SERI → TOLAK |
| tuning LGBM (3 konfigurasi) + 3 seed | 1,38618 | gain 0,0014 | SERI → TOLAK |
| lookup teks mirip (TF-IDF top-1) | RMSE ~1,7 pada sim ≥ 0,99 | — | TOLAK sebagai fitur langsung |
| hipotesis "belum dapat likes dekat waktu scrape" | zero-rate < 1 jam dari posting terakhir user = 0,263 (terendah) | — | TOLAK |
| bobot sampel device / adversarial | gain −0,0004 / −0,0016 (metrik device-match) | SERI | TOLAK |

Semua fitur berlabel lulus **uji perturbasi target** (y fold-valid diubah → fitur fold itu identik, selisih 0,0).

### Amandemen aturan SERI (perlu persetujuan)
Aturan asli membandingkan gain dengan std skor antar-fold (~0,02), yang didominasi perbedaan kesulitan fold, bukan
perbedaan model. Dengan aturan itu hanya skor teks yang lolos (CV ~1,364). **Usulan**: gain rata-rata per-fold > std
**selisih** per-fold (ddof=1) **dan** ≥ 4/5 fold membaik. Notebook v2: flag `SERI_RULE = "paired" | "std"`.

### Catatan aturan "lag hanya dari masa lalu"
Tetangga dua arah memakai label train yang tanggalnya setelah baris target. Dipakai karena test tersebar acak di
rentang waktu yang sama (2020–2026), sehingga label itu tersedia saat prediksi. Densitas memakai tanggal/username test
(tanpa label) → transduktif. **Perlu dicek terhadap aturan lomba.**

## FASE 8 — Final fit
Fold-mean dipertahankan. Uji kepadatan referensi tetangga (50% → 1,3885; 75% → 1,3939; 100% → 1,3876) tidak monoton
→ tidak ada bukti refit-full lebih baik.

---

## P0 — Device drift & gap CV↔LB (2026-11-10)

Riwayat LB: konstanta **2,32966** (CV 2,33586); blend3 v1 **1,45799** (CV 1,38490) → gap ≈ 0,073.

| Uji | Hasil |
|---|---|
| Share device | train Android 50,9% / iOS 36,3% / missing 3,5%; test 70,0% / 20,6% / 0% |
| Adversarial AUC | 0,6258; tanpa device 0,5236 |
| Keseragaman mix per user (TV-distance ke mix global, 6 user besar) | device: train 0,099 → **test 0,027**; media_type 0,224 → 0,237 (normal) |
| Share Android per tahun di test | datar 0,66–0,73 di semua tahun |
| Contoh | `@streamflixid` iOS 45% (train) → 21% (test); `@cinenusantara` 42% → 20% |

**Dua hipotesis diuji terhadap DUA titik LB:**

| Skenario | Konstanta (LB 2,32966) | Blend3 v1 (LB 1,45799) |
|---|---|---|
| H1: komposisi device bergeser, relasi device↔likes sama (reweight) | 2,45772 ✗ | 1,44691 |
| H2: device di test diacak, tak berhubungan dgn user/likes (simulasi) | 2,33586 ✓ | 1,44314 |

H1 gagal menjelaskan LB konstanta; **H2 konsisten dengan keduanya** dan menjelaskan ~0,058 dari gap 0,073
(sisa ~0,015: kemungkinan noise subset publik — belum terverifikasi). Kesimpulan [Medium confidence]:
`client_device` di test kemungkinan besar di-sampling ulang independen dari user/likes.

| Model | CV normal | CV device-acak (proxy LB di H2) |
|---|---|---|
| LGBM v1 dengan device | 1,40131 | 1,47714 |
| LGBM v1 tanpa device | 1,42904 | 1,42904 |
| LGBM v2 dengan device | 1,34392 | 1,40256 |
| **LGBM v2 tanpa device** | 1,37254 | **1,37254** |

Bila H2 benar, buang device memberi gain +0,030 (v2) / +0,048 (v1), 5/5 fold. Bila H2 salah, ongkosnya ~0,029.
Importance weighting (P0 awal di handoff) tidak membantu (SERI) — konsisten dengan H2, bukan H1.

**Rekomendasi (menunggu konfirmasi)**: kandidat final = v2 **tanpa** `client_device`. Satu submit kandidat ini
sekaligus menguji H2: LB ≈ 1,37–1,39 → H2 benar; LB ≈ 1,43 atau lebih buruk → H2 salah, kembali ke model dengan device.

## Risiko & item terbuka
- `SKIP_TRAIN` (inference dari checkpoint publik) belum diimplementasi — cek kewajiban guidebook.
- Fitur transduktif (densitas, tetangga dua arah) — cek aturan lomba.
- Target "< 1,3" (peringkat atas LB) belum tercapai di proxy mana pun; proxy terbaik saat ini ~1,37.
- Kuota submit 3/minggu, deadline 16 Nov 2026: pakai submit hanya untuk kandidat yang sekaligus menguji hipotesis.

## Verifikasi notebook v2 (`adikara_likes_v2.ipynb`, end-to-end di data asli, CPU, tanpa IndoBERTweet)

| Konfigurasi | Ridge | LightGBM | CatBoost | Blend NNLS nested (final) | Submission |
|---|---|---|---|---|---|
| `DROP_DEVICE=False` | 1,49912 | 1,34392 | 1,34090 | **1,33581** | `submission_v2_dengan_device.csv` |
| `DROP_DEVICE=True` | 1,52154 | 1,37254 | 1,37023 | **1,36576** | `submission_v2_tanpa_device.csv` |

Bobot blend (dengan device): ridge 0,0295 / lgb 0,4396 / catboost 0,5329. Aturan paired: MENANG (gain 0,00511 > 0,00325,
5/5); aturan std: SERI. IndoBERTweet belum ikut (butuh GPU Kaggle atau reuse OOF via `BERT_REUSE`).
Ekspektasi LB bila H2 benar [Low confidence]: tanpa device ≈ 1,366 + sisa gap ~0,015 ≈ 1,38; dengan device ≈ 1,40–1,42.

---

## v3 — Handoff V3 (device-free), 2026-11-11

Basis: notebook v2 dengan `DROP_DEVICE=True` permanen. Aturan SERI berpasangan (gain > std selisih, ≥4/5 fold, bukan 1 fold).
Eksperimen E0–E5 memakai early stopping di fold validasi (sama dengan baseline v2) agar sebanding; notebook v3 final memakai
**inner-split 10% dari train-fold** untuk early stopping (handoff §4.2).

| Eksperimen | CV device-free | per-fold | gain | std selisih | fold | verdict |
|---|---|---|---|---|---|---|
| E0 blend3 v2 (Ridge+LGBM+CB, NNLS nested) | 1,36576 | 1,36565 ± 0,01759 | — | — | — | baseline (reproduksi persis) |
| E1 hurdle LGBM (P(y>0)·E[log1p y\|y>0]) vs LGBM | 1,37124 | 1,37116 ± 0,01446 | +0,00126 | 0,00503 | 3/5 | SERI (AUC stage 1 = 0,944; RMSE stage 2 = 0,331) |
| E2 rezim censoring (umur, 7–30/30–90 hari, urutan per user) | 1,37119 | 1,37109 ± 0,01686 | +0,00133 | 0,00374 | 3/5 | SERI (umur = transformasi monoton `days_since_2020`) |
| E3 transformer multimodal | — | — | — | — | — | TIDAK DIJALANKAN (butuh GPU Kaggle) |
| E4 exact/near text match nested | 1,37348 | 1,37334 ± 0,02032 | −0,00091 | 0,00293 | 1/5 | SERI (perturbasi 5/5 lulus; coverage CV 4,07% vs test 2,70%) |
| E5a blend + hurdle (1 seed) | 1,36436 | 1,36426 ± 0,01659 | +0,00139 | 0,00127 | 4/5 | MENANG (tipis) |
| E5b blend + LGBM & hurdle 3 seed | 1,36375 | 1,36364 ± 0,01664 | +0,00200 | 0,00137 | 5/5 | MENANG (tipis) |

**Notebook v3 end-to-end (CPU, tanpa BERT, ES inner-split)** — `adikara_likes_v3.ipynb`, 38 sel, tanpa error:

| Model | CV | per-fold |
|---|---|---|
| Ridge | 1,52154 | 1,52145 ± 0,01599 |
| LightGBM ×3 seed | 1,37208 | 1,37195 ± 0,01896 |
| CatBoost | 1,37667 | 1,37651 ± 0,02114 |
| Hurdle ×3 seed | **1,36988** | 1,36980 ± 0,01480 |
| Blend NNLS nested (bobot .038/.227/.277/.460) | 1,36673 | 1,36662 ± 0,01729 |

- Blend vs hurdle: gain +0,00318, std selisih 0,00413, 4/5 → **SERI** → kandidat = hurdle (lebih sederhana).
- Temuan: ES di fold validasi optimistis — CatBoost 1,37023 (ES valid) → 1,37667 (ES inner). Angka v2 1,36576 karenanya sedikit optimistis;
  v3 tidak bisa dinyatakan "mengalahkan 1,36576" secara sebanding.
- Uji perturbasi TE 5/5 lulus (selisih 0,0); tetangga 5/5; skor teks fold 0.
- Assert hash fold dihapus; diganti assert struktur (fold 0–4, 5.232–5.233 baris, total 26.163).
- Kandidat: `submission_v3_device_free_hurdle.csv` (tidak menimpa `submission_final.csv`). Alternatif: `submission_v3_blend_nnls.csv`.
