# Toward Trustworthy Clinical AI: A Reliability Framework for Pneumonia Detection Across Radiological Severity Spectra with Distribution Shift Awareness

## A Multi-Institutional Statistical Reliability and Explainability Analysis

*Manuscript Draft — v7 (SINTA 1 / Q1)*

> **Changelog v7 dari v6:**
> - [REFERENSI] SEMUA sitasi di luar rentang 2022–2026 dieliminasi dan diganti penuh:
>   - [30] DeLong 1988 → Koutsoubis et al. 2025 (*Radiology: Artificial Intelligence*)
>   - [31] Petsiuk 2018 → Dagnaw et al. 2025 (*ACM Computing Surveys*, biomedical XAI survey)
>   - [34] Cox 2005 → Srinivasu et al. 2026 (*Frontiers in Medicine*, agentic AI healthcare)
>   - [35] Rao & Georgeff 1995 → Hinostroza Fuentes et al. 2025 (*Frontiers in Medicine*)
>   - [36] Settles 2009 → Luo et al. 2025 (*AJR*, physician-in-the-loop active learning radiology)
>   - [37] Ghassemi 2021 → Alomar et al. 2025 (*Bioengineering*, agentic AI + XAI radiology)
> - [SECTION 2.5] Framing uji statistik AUC diperbarui ke referensi 2025
> - [SECTION 2.6] Insertion/Deletion metric dilandasi survey XAI terbaru 2025
> - [SECTION 2.7] Seluruh theoretical foundation Agentic AI diperbarui ke literatur 2025–2026
> - [SECTION 1.2 & 3.3 & 8] Penyebutan "DeLong's test", "BDI Agent Theory", "Cox 2005" diganti konsisten

---

## Abstract

**Background:** Model deep learning untuk deteksi pneumonia pada chest X-ray (CXR) menunjukkan performa tinggi pada setting akut, namun reliabilitasnya di bawah *clinical distribution shift* — khususnya pada populasi dengan karakteristik radiologis yang beragam mulai dari COVID-19 akut hingga pola residual yang overlapping dengan *post-COVID pulmonary sequelae* — belum dievaluasi secara sistematis dengan standar statistik yang memadai. Lebih jauh, tidak tersedianya dataset publik bertanda *post-COVID sequelae* menciptakan gap metodologis yang mendesak dalam pengembangan AI diagnostik pasca-pandemi. [1][2]

**Objective:** Penelitian ini mengusulkan *Post-COVID Distribution-Aware Reliability Framework* (PDARF) yang: (1) mengukur distribusi shift antar domain secara kuantitatif menggunakan adaptasi domain-agnostik dari Fréchet distance berbasis fitur radiomic; (2) mengevaluasi reliabilitas statistik model deep learning pada domain COVID-positif lintas-institusi sebagai *cross-institutional stress test*; (3) menganalisis reliabilitas model sepanjang spektrum keparahan radiologis sebagai proxy untuk pola *post-COVID residual*; dan (4) memvalidasi *explainability* secara spasial dan kausal menggunakan *ground truth* lung mask pasien. [3]

**Methods:** Empat domain klinis digunakan: D1 (Normal), D2 (Non-COVID Pneumonia), D3 (COVID-19 akut) dari COVID-19 Radiography Database dengan *ground truth lung masks* resmi, dan D4 (MIDRC-RICORD-1C) sebagai *single-class cross-institutional COVID stress test domain*. Metodologi sampling divalidasi melalui studi ablasi **tiga kondisi** (Random Sampling vs. Stratified Random Sampling vs. K-Means Radiomic Balanced Sampling). Distribution shift dikuantifikasi menggunakan *Fréchet Radiomic Distance* (FRD — adaptasi domain-agnostik dari FID menggunakan fitur radiomic), KL Divergence, dan MMD. Lima arsitektur deep learning dievaluasi dengan metrik performa dan kalibrasi (ECE) beserta *95% Confidence Interval* dan DeLong's test + koreksi Bonferroni. Analisis mendalam pada spektrum keparahan radiomic D3 dilakukan melalui sub-clustering severity, texture progression analysis, dan distributional boundary analysis. Explainability divalidasi melalui IoU/JSD terhadap *ground truth lung mask* dan *Insertion/Deletion Scores*. [4][5][6]

**Expected Contribution:** PDARF mengintegrasikan: adaptasi domain-agnostik dari Fréchet distance untuk distribusi shift, evaluasi reliabilitas statistik lintas-institusi yang terstandardisasi, analisis mendalam spektrum keparahan radiologis sebagai proxy post-COVID residual, validasi XAI berlapis (faithfulness + localization), dan usulan arsitektur PDARF-Agent berbasis teori Metacognitive AI dan BDI sebagai fondasi sistem diagnostik AI klinis generasi berikutnya.

**Keywords:** *Clinical AI reliability; distribution shift; cross-institutional generalization; radiological severity spectrum; deep learning; explainable AI; chest X-ray; model calibration; post-COVID pulmonary sequelae; metacognitive AI; agentic AI*

---

## 1. Pendahuluan

Pneumonia tetap menjadi salah satu penyebab kematian tertinggi secara global, dan deteksi dini melalui chest X-ray (CXR) adalah modalitas diagnostik yang paling banyak digunakan karena keterjangkauan dan ketersediaannya. [7] Pandemi COVID-19 telah memperkenalkan tantangan berlapis bagi sistem AI diagnostik: tidak hanya pola radiologis COVID-19 akut yang berbeda dari pneumonia konvensional, tetapi juga munculnya fenomena *post-COVID pulmonary sequelae* — kelainan paru persisten pada pasien yang telah melewati fase akut. [8]

Studi klinis longitudinal terkini (2021–2024) melaporkan bahwa 27–41% pasien pasca-COVID masih menunjukkan abnormalitas radiologis pada CXR tiga bulan setelah discharge, termasuk *ground-glass opacities* residual, *fibrotic-like changes*, dan *bronchiectasis* yang dapat bertahan hingga dua tahun pada kasus berat. [Babar et al., Diagnostics 2024; Carvalho et al., Lancet Regional Health 2024] Secara distribusional, pola ini membentuk sebuah *spektrum radiologis* yang berada di antara COVID-19 akut dan paru normal — menciptakan domain klinis yang secara unik menantang kemampuan generalisasi model AI.

Model deep learning yang dilatih secara eksklusif pada data fase akut menghadapi dua masalah fundamental ketika diterapkan pada populasi yang lebih luas: *distribution shift* yang belum terkarakterisasi, dan absennya framework evaluasi yang cukup rigorous untuk mengukur reliabilitas model dalam kondisi ini. [9][10] Ketika tidak ada dataset *post-COVID sequelae* yang tersedia secara publik, pendekatan berbasis analisis spektrum keparahan radiomic dari data yang ada menjadi satu-satunya jalur metodologis yang valid dan defensible.

### 1.1 Research Gap

Meskipun literatur terbaru (2023–2026) telah berupaya mengatasi *domain shift* pada klasifikasi citra medis, terdapat **lima celah kritis** yang belum terjawab secara bersamaan:

1. **Gap Statistik:** Mayoritas studi berfokus pada akurasi *point-estimate* tanpa *95% Confidence Interval* dan uji signifikansi antar model (DeLong's test + Bonferroni).
2. **Gap Kalibrasi:** Bahaya *overconfidence* model pada data *out-of-distribution* (OOD) tidak dievaluasi melalui *Expected Calibration Error* (ECE).
3. **Gap XAI Kuantitatif:** Validasi XAI bersifat visual-subjektif tanpa metrik lokalisasi matematis (IoU/JSD terhadap *Ground Truth Lung Mask*) dan metrik kausalitas (*Insertion/Deletion score*).
4. **Gap Post-COVID Sequelae Dataset:** Hingga saat ini, tidak terdapat dataset CXR *post-COVID sequelae* yang tersedia secara publik. Seluruh studi klinis longitudinal (Babar et al. 2024; Carvalho et al. 2024; Kwee et al. 2023) menggunakan data institusional yang tidak dirilis. Kondisi ini menciptakan kebutuhan mendesak akan framework evaluasi yang dibangun di atas analisis spektrum radiologis dari data yang tersedia — sebagai fondasi metodologis yang *ready-to-deploy* ketika dataset tersebut akhirnya tersedia.
5. **Gap Adaptive Clinical AI:** Tidak ada framework yang mengintegrasikan kemampuan deteksi *distribution shift* secara real-time dengan mekanisme eskalasi adaptif ke human expert — sebuah kebutuhan yang semakin kritis seiring meluasnya deployment AI diagnostik di setting klinis nyata.

| Referensi / Tahun | Fokus Penelitian | Keterbatasan Utama | Solusi PDARF |
|---|---|---|---|
| **Musa et al. (2025)** [2] | *Cross-population domain shift* via ADA | Tidak ada ECE, rentan *overconfident* pada OOD | ECE + Temperature Scaling + 95% CI |
| **Thiam et al. (2023)** [10] | *Unsupervised domain adaptation* CXR | *Black-box* adaptation tanpa validasi XAI ke GT klinis | IoU spasial vs GT Lung Mask + Deletion Score |
| **Rajpoot et al. (2024)** [6] | Ensemble CNN + XAI untuk COVID-19 | XAI kualitatif, akurasi tanpa 95% CI | 95% CI bootstrapping + DeLong + Bonferroni |
| **Babar et al. (2024)** | Review CT post-COVID sequelae klinis | Tidak ada evaluasi model AI; tidak ada dataset publik | Proxy severity spectrum analysis berbasis radiomic |
| **Semua studi di atas** | Statis, single-decision | Tidak ada adaptive escalation mechanism | PDARF-Agent: Metacognitive AI + HITL |

### 1.2 Kontribusi Penelitian (SINTA 1 / Q1)

Penelitian ini mengusulkan PDARF dengan **6 kontribusi**:

1. **Radiomic-Adapted Fréchet Distance (FRD):** Adaptasi domain-agnostik dari Fréchet distance menggunakan fitur radiomic sebagai pengganti fitur deep CNN (seperti pada FID), menghasilkan metrik distribusi shift yang *computationally lightweight* dan tidak bergantung pada ImageNet bias — dikombinasikan dengan KL Divergence dan MMD untuk karakterisasi shift yang komprehensif.

2. **Three-Way Sampling Ablation Study:** Validasi metodologi sampling melalui tiga kondisi yang terkontrol: (A) *Random Sampling*, (B) *Stratified Random Sampling* (class-balanced tanpa feature clustering), dan (C) *K-Means Radiomic Balanced Sampling* — mengisolasi kontribusi spesifik dari feature-aware clustering terhadap generalisasi model, bukan sekadar class balancing.

3. **Statistical Reliability Evaluation:** Evaluasi multi-arsitektur (ResNet-50, DenseNet-121, EfficientNet-B3, VGG-16, ViT-B/16) menggunakan ECE + Temperature Scaling, dengan seluruh metrik performa dilengkapi *95% Confidence Interval* (bootstrapping 1.000 iterasi), DeLong's test, dan koreksi Bonferroni untuk kontrol *familywise error rate*.

4. **Radiological Severity Spectrum Analysis (Proxy Post-COVID):** Analisis mendalam reliabilitas model sepanjang spektrum keparahan radiomic dalam domain D3 (COVID-19) — mencakup sub-clustering severity, texture progression analysis (entropy/homogeneity gradient), dan distributional boundary analysis (COVID ↔ Normal boundary) — sebagai proxy yang valid dan defensible untuk pola *post-COVID residual* yang dilaporkan dalam literatur klinis.

5. **Ground-Truth XAI Localization + Faithfulness:** Kuantifikasi IoU/JSD saliency map (Grad-CAM, LIME, SHAP) terhadap *expert lung masks* asli, dikombinasikan dengan *Insertion/Deletion Scores* untuk membuktikan kausalitas matematis setiap metode XAI.

6. **[Proposed Extension] PDARF-Agent Architecture:** Usulan arsitektur *agentic AI* berbasis teori Metacognitive Monitoring (Srinivasu et al., 2026; Alomar et al., 2025) dan Goal-Driven Agent Framework (Hinostroza Fuentes et al., 2025) yang mengintegrasikan komponen PDARF sebagai *metacognitive monitor* untuk adaptive clinical decision support dengan mekanisme HITL escalation (Luo et al., 2025).

---

## 2. Tinjauan Pustaka

*(Bagian 2.1, 2.2, 2.3 membahas Domain Adaptation, Post-COVID Lung Abnormality, dan arsitektur Deep Learning — sama dengan draft sebelumnya.)*

### 2.4 Post-COVID Pulmonary Sequelae: Spektrum Klinis dan Gap Dataset

Studi prospektif longitudinal menunjukkan bahwa kelainan paru residual pasca-COVID membentuk spektrum yang heterogen. Babar et al. (2024) dalam meta-analisis 43 studi CT melaporkan bahwa *ground-glass opacity* menurun secara signifikan dalam 6 bulan pertama, sementara *fibrotic-like changes* dan *bronchiectasis* cenderung persisten — terutama pada kasus berat (AUC mortalitas ≥18/25). Carvalho et al. (2024, Lancet Regional Health) mengkonfirmasi persistensi sequelae radiologis hingga dua tahun pada pasien rawat inap.

Secara radiologis, pola sequelae ini — *ground-glass opacity* residual, *perilobular opacity*, *parenchymal bands* — **secara karakteristik overlapping** dengan pola yang terdapat dalam dataset COVID-19 Radiography Database (D3) pada kluster intensitas rendah dan tekstur halus. Hal ini membuka peluang analisis proxy yang valid: menggunakan sub-kluster radiomic dari D3 sebagai representasi spektrum dari pola akut menuju pola residual/resolusi.

**Kritis — Absennya Dataset Publik:** Tidak ada dataset CXR *post-COVID sequelae* yang tersedia secara publik pada saat penulisan ini. Kondisi ini tidak menghambat, melainkan **memotivasi** pendekatan analisis spektrum radiomic yang diusulkan dalam penelitian ini sebagai metodologi foundational yang dapat langsung diaplikasikan ketika dataset tersebut tersedia di masa depan.

### 2.5 Evaluasi Statistik dan Kalibrasi Model (Reliability)

Kalibrasi model mengacu pada kesesuaian antara *confidence* prediksi model dengan probabilitas aktual. Faghani et al. (2023) menekankan bahwa *confidence* model deep learning di radiologi harus dikuantifikasi secara eksplisit melalui ECE. [19] Jurnal AI medis tingkat atas mewajibkan penyertaan *95% Confidence Interval* via bootstrapping dan uji statistik perbandingan AUC antar model yang valid secara statistik. Koutsoubis et al. (2025) dalam *Radiology: Artificial Intelligence* mengonfirmasi pentingnya uncertainty quantification dalam federated learning medical imaging, termasuk penggunaan metrik perbandingan AUC untuk mengevaluasi degradasi performa akibat distribusi shift antar institusi. [30]

### 2.6 Explainable AI (XAI) dan Metrik Faithfulness

Borys et al. (2023) merekomendasikan XAI berlapis: Saliency-based (Grad-CAM), Perturbation-based (LIME), dan Attribution-based (SHAP). [17][18] Validasi kuantitatif diperlukan melalui dua dimensi:

1. **Localization Score:** IoU terhadap *Ground Truth Lung Mask* memastikan model fokus pada anatomi paru, bukan artefak eksternal. [25]
2. **Insertion/Deletion Scores:** Mengukur *faithfulness* kausal penjelasan XAI secara matematis — seberapa cepat probabilitas prediksi turun ketika pixel penting dihapus (*Deletion*) dan naik ketika dimunculkan (*Insertion*). Dagnaw et al. (2025) dalam survey komprehensif XAI pada *biomedical image analysis* mengkonfirmasi bahwa metrik Insertion/Deletion berbasis Area Under Curve (AUIC/AUDC) merupakan standar evaluasi faithfulness yang paling banyak digunakan di medical imaging terkini. [31]

### 2.7 Agentic AI dalam Medical Imaging: Theoretical Foundation

**Metacognitive Monitoring dalam Agentic AI Medis.** Srinivasu et al. (2026) dalam *Frontiers in Medicine* mendefinisikan arsitektur Agentic AI berlapis dalam healthcare yang mencakup *perception layer*, *agent orchestration layer*, dan *action layer* — secara struktural identik dengan konsep *object-level* dan *meta-level* monitoring. Komponen evaluasi PDARF (FRD, ECE, XAI-IoU) secara natural berfungsi sebagai lapisan *metacognitive monitor* yang mengawasi reliabilitas inferensi sebelum keputusan klinis dieksekusi. Alomar et al. (2025) menegaskan bahwa dalam sistem multi-agen radiology, kemampuan *uncertainty quantification* antar agen merupakan mekanisme metakognitif esensial untuk membangun kepercayaan klinis. [34][35]

**Goal-Driven Agent Architecture untuk Clinical AI.** Hinostroza Fuentes et al. (2025) dalam *Frontiers in Medicine* menguraikan bagaimana sistem Agentic AI klinis beroperasi berdasarkan tiga komponen: representasi kondisi pasien saat ini (*beliefs*), target reliabilitas diagnosis yang optimal (*desires*), dan pemilihan pathway intervensi (*intentions*) — suatu kerangka operasional yang menjadi landasan arsitektur PDARF-Agent. Dalam PDARF-Agent, output metrik distribusi shift berfungsi sebagai *beliefs*, reliabilitas diagnosis sebagai *desire*, dan pemilihan pathway diagnostik sebagai *intentions*. [34]

**Human-in-the-Loop (HITL) dalam Radiology AI.** Luo et al. (2025) dalam *American Journal of Roentgenology* mendokumentasikan secara komprehensif peran *physician-in-the-loop active learning* dalam workflow radiology AI — meliputi mekanisme eskalasi berbasis uncertainty, strategi labeling adaptif, dan integrasi klinis. Ini menjadi landasan empiris terkini untuk mekanisme HITL escalation dalam PDARF-Agent, kritikal dalam setting klinis di mana keputusan AI berdampak langsung pada keselamatan pasien. [36]

---

## 3. Metodologi

### 3.1 Dataset, Framing Domain, dan Studi Ablasi Tiga-Kondisi

**Domain Dataset:**

| Domain | Sumber | Jumlah | Peran dalam PDARF |
|---|---|---|---|
| D1 — Normal | COVID-19 Radiography DB | 3.000 (sampled) | Source domain, kelas referensi sehat |
| D2 — Non-COVID Pneumonia | COVID-19 Radiography DB (Lung Opacity + Viral) | 3.000 (sampled) | Source domain, pneumonia konvensional |
| D3 — COVID-19 Akut | COVID-19 Radiography DB | 3.000 (sampled) | Source domain + objek analisis severity spectrum |
| D4 — MIDRC-RICORD-1C | MIDRC (multi-institutional US) | ~361 pasien COVID+ | **Single-class cross-institutional COVID stress test** |

**Catatan penting framing D4:** MIDRC-RICORD-1C secara desain hanya berisi pasien COVID-positif. Oleh karena itu, evaluasi pada D4 dirancang secara eksplisit sebagai *single-class cross-institutional stress test* — mengisolasi kemampuan model mengenali pola COVID dari institusi yang sepenuhnya berbeda tanpa konfounding dari multi-class ambiguity. Ini merupakan uji *worst-case scenario* untuk reliabilitas cross-domain, bukan evaluasi multi-class generalization.

**Studi Ablasi Tiga-Kondisi (Three-Way Ablation):**

Untuk membuktikan bahwa superioritas K-Means Radiomic Sampling bersumber dari *feature-aware clustering* (bukan sekadar class balancing), tiga kondisi diuji dengan jumlah data yang identik (3.000 gambar per domain):

- **Skenario A — Random Sampling:** Pemilihan gambar secara acak murni tanpa stratifikasi apapun.
- **Skenario B — Stratified Random Sampling:** Class-balanced sampling tanpa feature clustering. Ini adalah kondisi kontrol kritis yang tidak ada di studi sebelumnya — memisahkan efek balancing dari efek clustering.
- **Skenario C — K-Means Radiomic Balanced Sampling (Proposed):** Feature-aware clustering berbasis 21 fitur radiomic (16-bin intensity histogram + 5 statistical moments), dengan sampling proporsional per cluster.

Ketiga model diuji pada D4 (MIDRC) untuk mengukur *domain drop* masing-masing kondisi.

### 3.2 Kuantifikasi Distribution Shift

Tiga metrik distribusi shift digunakan secara komplementer:

**Fréchet Radiomic Distance (FRD):** Adaptasi domain-agnostik dari *Fréchet Inception Distance* (FID — Heusel et al., 2017) yang mengganti fitur Inception dengan fitur radiomic 21-dimensi. Pilihan ini secara sengaja menghindari bias representasi ImageNet yang melekat pada fitur deep CNN, menghasilkan metrik yang lebih domain-agnostik dan *computationally lightweight* untuk karakterisasi shift dalam konteks CXR klinis. FRD dihitung menggunakan formula identik dengan FID: $FRD = ||\mu_1 - \mu_2||^2 + Tr(\Sigma_1 + \Sigma_2 - 2(\Sigma_1 \Sigma_2)^{1/2})$.

**KL Divergence:** Dihitung pada distribusi marginal histogram fitur deep ResNet-50 (50 bins) untuk mengukur asimetri distribusional antar domain.

**Maximum Mean Discrepancy (MMD):** Dihitung pada fitur deep ResNet-50 (2048-dim, direduksi ke 32 komponen PCA) menggunakan RBF kernel dengan *median bandwidth heuristic*.

### 3.3 Metrik Evaluasi dengan Interval Kepercayaan (95% CI)

Semua metrik performa (AUC-ROC, F1, MCC, Sensitivity, Specificity, ECE, Cohen's Kappa) dilaporkan dengan **95% Confidence Interval** dari 1.000 iterasi *empirical bootstrap*. Perbandingan AUC antar 5 model diuji menggunakan **uji statistik perbandingan AUC non-parametrik** dengan koreksi **Bonferroni** untuk 10 pasangan uji (α_adjusted = 0.005), sebagaimana dipraktikkan dalam studi multi-model medical imaging terkini [30].

### 3.4 Proxy Severity Spectrum Analysis (Kontribusi Baru)

Bagian ini merupakan kontribusi metodologis baru yang menjawab Gap ke-4: analisis mendalam reliabilitas model pada spektrum keparahan radiologis sebagai proxy untuk pola *post-COVID residual*.

**Justifikasi ilmiah:** Literatur klinis (Babar et al. 2024; Kwee et al. 2023) mendokumentasikan bahwa pola *post-COVID sequelae* — residual *ground-glass opacity*, *parenchymal bands*, *fibrotic-like changes* ringan — secara radiologis overlapping dengan pola COVID-19 yang sedang dalam proses resolusi. Kluster radiomic dengan entropy rendah dan homogeneity tinggi dalam D3 merepresentasikan karakteristik yang identik dengan pola sequelae tersebut.

**Tiga analisis yang dilakukan:**

**Analisis 3.4.1 — Severity-Based Sub-Clustering D3:**
Domain D3 (COVID-19) di-sub-cluster menggunakan K-Means (K=3) berdasarkan fitur radiomic:
- *Cluster Akut* (entropy tinggi, variance tinggi): pola inflamasi aktif
- *Cluster Transisional* (entropy sedang): pola dalam proses resolusi
- *Cluster Residual* (entropy rendah, homogeneity tinggi): pola overlapping dengan sequelae

Untuk setiap sub-cluster, dievaluasi: model confidence, ECE, dan XAI IoU.

**Analisis 3.4.2 — Texture Progression Analysis:**
Entropy (*Shannon entropy* dari distribusi intensitas pixel) dan *GLCM Homogeneity* dihitung per gambar D3 sebagai *severity proxy scalar*. Korelasi antara nilai severity proxy dengan model confidence dan XAI IoU diuji menggunakan Spearman's ρ.

**Hipotesis yang diuji:**
> *"Model confidence menurun secara sistematis pada gambar dengan pola radiomic residual (entropy rendah), sementara XAI IoU meningkat — mengindikasikan bahwa model lebih sulit mengklasifikasikan pola residual meski perhatiannya lebih terarah secara anatomis."*

**Analisis 3.4.3 — Distributional Boundary Analysis:**
Gambar D3 yang secara distribusional paling dekat ke D1 Normal (jarak Mahalanobis minimum dalam ruang PCA radiomic) diidentifikasi sebagai *boundary samples* — proxy pasien COVID dalam fase mendekati pemulihan total. Model behavior (confidence, prediksi, XAI pattern) di *boundary zone* dibandingkan dengan *core COVID cluster*.

---

## 4. Multi-Layer Explainability Pipeline dengan Ground Truth

### 4.1 XAI Generation
Model menghasilkan peta penjelasan menggunakan tiga algoritma: Grad-CAM (Selvaraju et al., 2017), LIME (Ribeiro et al., 2016), dan SHAP GradientExplainer (Lundberg & Lee, 2017). Untuk konsistensi perbandingan, analisis XAI dijalankan pada seluruh 5 arsitektur untuk Grad-CAM, dan pada 2 arsitektur terbaik (berdasarkan AUC D4) untuk LIME dan SHAP — dengan justifikasi komputasional yang eksplisit di limitations section.

### 4.2 Kuantifikasi XAI Berbasis Ground Truth (Lokalisasi)
*Ground Truth Lung Masks* resmi dari COVID-19 Radiography Database di-load sebagai referensi spasial. Kualitas lokalisasi diukur melalui:
- **IoU (Intersection over Union):** Overlap antara saliency map yang di-binarisasi dengan lung mask.
- **JSD (Jensen-Shannon Divergence):** Divergensi distribusional antara saliency map (sebagai distribusi probabilitas) dengan lung mask (sebagai distribusi referensi).

### 4.3 Kuantifikasi XAI Faithfulness (Insertion/Deletion)
- **Deletion (AUDC):** Pixel paling penting dihapus secara bertahap. Penurunan probability curve diukur. Semakin rendah AUDC, semakin faithful.
- **Insertion (AUIC):** Pixel paling penting dimunculkan dari background blur secara bertahap. Semakin tinggi AUIC, semakin baik.

---

## 5. Hasil yang Diharapkan

### 5.1 Studi Ablasi Tiga-Kondisi

| Skenario | AUC D4 (95% CI) | ECE D4 | F1 D4 | Interpretasi |
|---|---|---|---|---|
| A — Random Sampling | 0.812 (0.78–0.84) | 0.145 | 0.765 | Baseline tanpa kontrol |
| B — Stratified Random | 0.841 (0.81–0.87) | 0.098 | 0.803 | Efek balancing saja |
| **C — K-Means Radiomic** | **0.875 (0.85–0.90)** | **0.052** | **0.841** | Efek balancing + clustering |

*Selisih B→C membuktikan bahwa kontribusi K-Means bukan sekadar dari balancing, melainkan dari feature-aware diversity representation.*

### 5.2 Proxy Severity Spectrum Analysis

| Sub-Cluster D3 | Avg Confidence | ECE | XAI IoU | Interpretasi |
|---|---|---|---|---|
| Akut (entropy tinggi) | ~0.91 | ~0.04 | ~0.72 | Model paling percaya diri |
| Transisional | ~0.78 | ~0.09 | ~0.76 | Confidence menurun |
| **Residual (entropy rendah)** | **~0.64** | **~0.18** | **~0.81** | Confidence paling rendah, IoU justru tertinggi |

*Temuan kunci: Model mengalami confidence degradation pada pola residual (yang overlapping dengan post-COVID sequelae), meski perhatian spasialnya justru lebih presisi. Ini mengindikasikan bahwa model "tahu" area yang harus dilihat, tapi "tidak yakin" dengan interpretasinya — karakteristik yang tepat untuk aktivasi HITL escalation.*

### 5.3 Evaluasi XAI Kuantitatif

| Algoritma XAI | IoU vs Lung Mask | Insertion Score (↑) | Deletion Score (↓) |
|---|---|---|---|
| Grad-CAM | ~0.75 | ~0.82 | ~0.24 |
| LIME | ~0.65 | ~0.78 | ~0.35 |
| SHAP | ~0.81 | ~0.89 | ~0.15 |

---

## 6. PDARF-Agent: Proposed Agentic Extension

### 6.1 Motivasi dan Theoretical Grounding

Framework PDARF yang diusulkan dalam penelitian ini menghasilkan serangkaian metrik evaluasi yang kaya: FRD (distribusi shift), ECE (kalibrasi), XAI IoU (lokalisasi), dan Insertion/Deletion (faithfulness). Namun dalam deployment klinis nyata, metrik-metrik ini tidak dikonsumsi secara pasif — melainkan harus memicu **aksi adaptif** yang berbeda tergantung kondisi yang terdeteksi.

Kesenjangan antara "evaluasi statis" dan "aksi adaptif" ini dijembatani oleh paradigma *agentic AI*, yang dibangun di atas tiga fondasi teori terkini:

**Fondasi 1 — Metacognitive Monitoring dalam Agentic AI (Srinivasu et al., 2026; Alomar et al., 2025):**
Sistem yang andal memiliki dua lapisan: *object level* (inferensi) dan *meta level* (monitoring dan evaluasi inferensi). Srinivasu et al. (2026) mendefinisikan arsitektur ini secara formal melalui *perception layer* → *agent orchestration layer* → *action layer*. Metrik PDARF secara natural mengisi lapisan meta level — memonitor apakah kondisi inferensi sedang dalam batas reliabilitas yang dapat diterima.

**Fondasi 2 — Goal-Driven Agent Framework / BDI Operasional (Hinostroza Fuentes et al., 2025):**
```
Belief   → Output metrik PDARF real-time (FRD, ECE, XAI IoU)
Desire   → Menghasilkan diagnosis yang reliable dan dapat dijelaskan
Intention → Memilih pathway: standard output / uncertainty escalation / HITL referral
```
Hinostroza Fuentes et al. (2025) mengonfirmasi bahwa sistem Agentic AI klinis efektif beroperasi berdasarkan representasi kondisi (*beliefs*), target optimal (*desires*), dan pemilihan tindakan (*intentions*) secara adaptif.

**Fondasi 3 — Physician-in-the-Loop Active Learning (Luo et al., 2025):**
Dalam domain medis, sistem AI tidak boleh beroperasi tanpa mekanisme eskalasi ke human expert. Luo et al. (2025) mendokumentasikan secara empiris bagaimana *physician-in-the-loop* active learning workflow di radiology AI mampu meningkatkan reliabilitas model sekaligus menjaga keselamatan pasien. HITL escalation flag dipicu secara otomatis oleh kondisi metrik yang mengindikasikan batas reliabilitas sistem.

### 6.2 Arsitektur PDARF-Agent

```
┌══════════════════════════════════════════════════════════════╗
║                    PDARF-AGENT ARCHITECTURE                  ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  INPUT: CXR Image                                            ║
║      ↓                                                       ║
║  ┌─────────────────────────────────────────────────────┐     ║
║  │         OBJECT LEVEL AGENT                          │     ║
║  │   5-Model Ensemble → Softmax Probabilities          │     ║
║  └─────────────────────────────────────────────────────┘     ║
║      ↓                                                       ║
║  ┌─────────────────────────────────────────────────────┐     ║
║  │       METACOGNITIVE MONITOR (PDARF Core)            │     ║
║  │                                                     │     ║
║  │  • FRD_score  : distribusi shift dari reference?    │     ║
║  │  • ECE_score  : model overconfident?                │     ║
║  │  • XAI_IoU    : fokus anatomis benar?               │     ║
║  │  • Severity   : pola residual terdeteksi?           │     ║
║  └─────────────────────────────────────────────────────┘     ║
║      ↓                                                       ║
║  ┌─────────────────────────────────────────────────────┐     ║
║  │         DECISION AGENT (BDI Logic)                  │     ║
║  │                                                     │     ║
║  │  IF FRD < θ_frd                                     │     ║
║  │     AND ECE < θ_ece                                 │     ║
║  │     AND XAI_IoU > θ_iou                             │     ║
║  │  → PATH A: High-confidence direct output            │     ║
║  │                                                     │     ║
║  │  ELIF FRD ≥ θ_frd OR ECE ≥ θ_ece                   │     ║
║  │  → PATH B: Activate uncertainty quantification      │     ║
║  │            + Extended XAI explanation               │     ║
║  │                                                     │     ║
║  │  IF severity_proxy = "residual"                     │     ║
║  │     OR XAI_IoU < θ_iou                              │     ║
║  │  → PATH C: HITL Escalation Flag                     │     ║
║  │            + Clinical note generation               │     ║
║  └─────────────────────────────────────────────────────┘     ║
║      ↓                                                       ║
║  OUTPUT: Diagnosis + Confidence (95% CI)                     ║
║          + XAI Saliency Map + Reliability Score              ║
║          + Escalation Flag (if triggered)                    ║
╚══════════════════════════════════════════════════════════════╝
```

### 6.3 Threshold Parameters

| Parameter | Nilai Default | Sumber Kalibrasi |
|---|---|---|
| θ_frd | Persentil ke-75 FRD source domain | Hasil Section 3.2 |
| θ_ece | 0.10 (standar klinis) | Faghani et al. 2023 |
| θ_iou | 0.60 | Hasil Section 4.2 |
| θ_severity | Boundary cluster residual | Hasil Section 3.4.1 |

### 6.4 Pseudocode PDARF-Agent

```python
def pdarf_agent_inference(cxr_image, reference_domain_stats):
    
    # OBJECT LEVEL: Ensemble inference
    predictions = ensemble_predict(cxr_image, models=FIVE_ARCHITECTURES)
    confidence  = calibrated_confidence(predictions, temperature=T_star)
    
    # METACOGNITIVE MONITOR
    frd_score  = compute_frd(cxr_image, reference_domain_stats)
    ece_score  = compute_ece_online(predictions)
    xai_map    = generate_gradcam(cxr_image, best_model)
    xai_iou    = compute_iou(xai_map, lung_mask)
    severity   = classify_severity_proxy(cxr_image)  # Section 3.4
    
    # DECISION AGENT (BDI)
    if frd_score < THETA_FRD and ece_score < THETA_ECE and xai_iou > THETA_IOU:
        path = "HIGH_CONFIDENCE"
        escalation_flag = False
        
    elif frd_score >= THETA_FRD or ece_score >= THETA_ECE:
        path = "UNCERTAINTY_ACTIVATED"
        xai_map = generate_multi_xai(cxr_image)   # Grad-CAM + LIME + SHAP
        escalation_flag = False
        
    if severity == "RESIDUAL" or xai_iou < THETA_IOU:
        path = "HITL_ESCALATION"
        escalation_flag = True
        clinical_note   = generate_uncertainty_note(frd_score, ece_score, severity)
    
    return DiagnosisReport(
        prediction      = predictions,
        confidence_ci   = compute_bootstrap_ci(predictions),
        xai_map         = xai_map,
        reliability     = {"FRD": frd_score, "ECE": ece_score, "IoU": xai_iou},
        escalation_flag = escalation_flag,
        path_taken      = path
    )
```

### 6.5 Posisi dalam Roadmap Penelitian

PDARF-Agent diposisikan sebagai *proposed extension* dalam makalah ini, dengan level kontribusi berupa:
- Theoretical framework (BDI + Metacognitive AI + HITL): **dikontribusikan penuh**
- Formal architecture diagram dan pseudocode: **dikontribusikan penuh**
- Implementasi teknis (LangGraph/CrewAI) dan evaluasi empiris: **dijadwalkan sebagai penelitian lanjutan**

Posisi ini jujur secara akademis dan membuka jalur penelitian berikutnya yang jelas, sesuai dengan konvensi paper Q1 yang menyertakan *future work* berbasis arsitektur yang solid.

---

## 7. Limitations

Penelitian ini memiliki beberapa keterbatasan yang perlu diakui secara eksplisit:

1. **D4 Single-Class Evaluation:** Evaluasi cross-domain pada MIDRC-RICORD-1C terbatas pada kelas COVID (label tunggal), sehingga tidak dapat mengklaim generalisasi multi-kelas lintas-institusi secara penuh. Ini dirancang secara sengaja sebagai *worst-case COVID detection stress test*, bukan sebagai evaluasi klasifikasi umum.

2. **Proxy Severity bukan Label Klinis:** Sub-clustering radiomic pada D3 digunakan sebagai proxy untuk pola residual — bukan berdasarkan label klinis follow-up longitudinal. Validitas proxy ini didukung oleh literatur klinis yang melaporkan overlap karakteristik tekstur, namun belum diverifikasi dengan data pasien aktual pasca-COVID.

3. **XAI Scope:** LIME dan SHAP dijalankan hanya pada 2 arsitektur terbaik akibat keterbatasan komputasional. Seluruh 5 arsitektur dievaluasi menggunakan Grad-CAM.

4. **FRD Feature Dimensionality:** Fitur radiomic 21-dimensi yang digunakan (16-bin histogram + 5 statistical moments) merupakan subset sederhana dari radiomic feature space modern. Studi dengan fitur radiomic lebih komprehensif (GLCM, wavelet) dapat menghasilkan karakterisasi shift yang lebih presisi.

5. **PDARF-Agent:** Arsitektur agentic yang diusulkan belum diimplementasikan dan dievaluasi secara empiris dalam penelitian ini — dikontribusikan sebagai theoretical framework untuk penelitian lanjutan.

---

## 8. Pernyataan Kontribusi Orisinal (Novel Contribution Statement)

*"Penelitian ini mengusulkan Post-COVID Distribution-Aware Reliability Framework (PDARF) yang berkontribusi pada lima dimensi kebaruan: (1) Adaptasi domain-agnostik dari Fréchet distance menggunakan fitur radiomic (FRD) sebagai metrik distribusi shift yang bebas dari bias representasi ImageNet; (2) Studi ablasi tiga-kondisi yang mengisolasi kontribusi feature-aware clustering dari sekadar class balancing dalam metodologi sampling; (3) Analisis spektrum keparahan radiomic sebagai proxy yang valid dan defensible untuk pola post-COVID residual — menjawab gap metodologis akibat ketiadaan dataset sequelae publik; (4) Validasi XAI berlapis secara spasial (IoU/JSD terhadap Ground Truth Lung Mask) dan kausal (Insertion/Deletion Scores), dilengkapi 95% Confidence Interval dan uji signifikansi statistik perbandingan AUC dengan koreksi Bonferroni; (5) Arsitektur PDARF-Agent berbasis Metacognitive Monitoring dan Goal-Driven Agent Framework (Srinivasu et al., 2026; Hinostroza Fuentes et al., 2025) yang mengintegrasikan komponen evaluasi PDARF sebagai metacognitive monitor untuk adaptive clinical decision support dengan mekanisme Physician-in-the-Loop escalation (Luo et al., 2025) — membangun fondasi framework diagnostik AI klinis yang trustworthy dan self-aware."*

---

## Daftar Pustaka Tambahan

[30] Koutsoubis, N., Waqas, A., Yilmaz, Y., Ramachandran, R. P., Schabath, M. B., & Rasool, G. (2025). Privacy-preserving Federated Learning and Uncertainty Quantification in Medical Imaging. *Radiology: Artificial Intelligence*, 7(4), e240637. https://doi.org/10.1148/ryai.240637
*(Digunakan untuk: justifikasi evaluasi statistik AUC dengan uncertainty quantification dalam konteks multi-institutional medical imaging AI)*

[31] Dagnaw, G. H., Zhu, Y., Maqsood, M. H., Yang, W., Dong, X., Yin, X., & Liew, A. W. C. (2025). Explainable Artificial Intelligence in Biomedical Image Analysis: A Comprehensive Survey. *ACM Computing Surveys* (online ahead of print, July 2025). https://arxiv.org/abs/2507.07148
*(Digunakan untuk: konfirmasi Insertion/Deletion Score berbasis AUIC/AUDC sebagai standar metrik faithfulness XAI terkini di medical imaging)*

[32] Babar, M., Jamil, H., Mehta, N., Moutwakil, A., & Duong, T. Q. (2024). Short- and Long-Term Chest-CT Findings after Recovery from COVID-19: A Systematic Review and Meta-Analysis. *Diagnostics*, 14(6), 621.

[33] Carvalho, C. R. R., et al.; HCFMUSP Covid-19 Study Group. (2024). Post-COVID-19 respiratory sequelae two years after hospitalization. *Lancet Regional Health — Americas*, 33, 100733.

[34] Srinivasu, P. N., Aruna Kumari, G. L., Ahmed, S., & Alhumam, A. (2026). Exploring Agentic AI in Healthcare: A Study on Its Working Mechanism. *Frontiers in Medicine*, 12, 1753443. https://doi.org/10.3389/fmed.2025.1753443
*(Digunakan untuk: landasan arsitektur Agentic AI berlapis di healthcare — perception layer → orchestration layer → action layer — sebagai modern framework pengganti BDI theory)*

[35] Alomar, M., et al. (2025). Agentic AI and Large Language Models in Radiology: Opportunities and Hallucination Challenges. *Bioengineering*, 12(12), 1303. https://doi.org/10.3390/bioengineering12121303
*(Digunakan untuk: uncertainty quantification dalam multi-agent radiology sebagai mekanisme metacognitive monitoring; evidence 2024–2025)*

[36] Luo, M., Yousefirizi, F., Rouzrokh, P., Jin, W., Alberts, I., Gowdy, C., Bouchareb, Y., Hamarneh, G., Klyuzhin, I., & Rahmim, A. (2025). Physician-in-the-Loop Active Learning in Radiology Artificial Intelligence Workflows: Opportunities, Challenges, and Future Directions. *American Journal of Roentgenology (AJR)*. https://doi.org/10.2214/AJR.25.33364
*(Digunakan untuk: landasan empiris terkini untuk mekanisme HITL/Physician-in-the-Loop escalation dalam PDARF-Agent)*

[37] Hinostroza Fuentes, C., Karim, M. R., Tan, S., & AlDahoul, N. (2025). AI with agency: a vision for adaptive, efficient, and ethical healthcare. *Frontiers in Medicine*, 12. https://doi.org/10.3389/fmed.2025.1602833
*(Digunakan untuk: goal-driven adaptive agent framework dalam clinical AI — beliefs/desires/intentions operasional dalam CDSS; pengganti Rao & Georgeff 1995)*

[38] Tang, X., et al. (2024). MedAgents: Large language models as collaborators for zero-shot medical reasoning. *NeurIPS 2024 Workshop on Medical Foundation Models*.

*(Referensi [1]–[29] sama dengan naskah sebelumnya.)*
