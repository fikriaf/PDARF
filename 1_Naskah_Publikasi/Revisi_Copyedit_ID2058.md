# Revisi Copyedit — Naskah 49 / ID 2058

Hanya 25 komentar copyeditor di `Naskah49_ID2058_Copyedit.docx`. Tiap butir: kutipan asli → teks revisi.

| # | Isu | Status |
|---|---|---|
| 0 | "severity" = proksi | FIX |
| 1 | label D2 + sumber dataset | FIX |
| 2 | split per pasien, duplikasi, seed | FIX |
| 3 | aturan inklusi D4, pasien unik | FIX |
| 4 | beda A vs B | FIX |
| 5 | KL simetris vs satu arah | FIX |
| 6 | PCA/standardisasi/bandwidth/n MMD | FIX |
| 7 | presisi tautologis | OK + 1 kalimat |
| 8 | fitur global ≠ lesi | FIX |
| 9 | label operasional, standardisasi, seed | FIX |
| 10 | JSD: campuran + normalisasi | FIX |
| 11 | n = 1 | FIX (abstrak) |
| 12 | Mean P(COVID) ≠ maks softmax | FIX |
| 13 | % reduksi ECE | OK |
| 14 | temperature fit di eval set | FIX |
| 15 | 0,956 − 0,855 | OK |
| 16 | konfigurasi self-reference | FIX (salah label) |
| 17 | uji statistik pada test bocor | FIX |
| 18 | ucapan terima kasih ke penulis kedua | AUTHOR |
| 19 | funding | AUTHOR |
| 20 | ethics | AUTHOR |
| 21 | "Appendix" tidak ada | FIX |
| 22 | Cohen (1988) | OK |
| 23 | Mahalanobis | FIX |
| 24 | Sebastian (2012) | FIX |

---

## 0 — "severity" = proksi

**Kutipan (Metode):** "Severity variation is therefore analyzed using a proxy approach with explicit interpretive limits, rather than validated clinical post-COVID labels."

**Revisi — sisipkan setelah kalimat itu:**
> Throughout this article, severity refers to a radiomic proxy ordering derived from global texture features, not to a clinically validated disease severity grade.

**Revisi — abstrak, ganti kalimat penutup:**
> The framework supports integrated assessment of distribution shift, robustness, calibration, and proxy severity, while explainability validation remains preliminary.

---

## 1 — label D2 + sumber dataset

**Kutipan:** "D1–D3 were constructed from the COVID-19 Radiography Database: Normal for D1, Viral Pneumonia plus Lung Opacity for D2, and COVID for D3. D2 is an operational grouping of the original categories. D4 used a local MIDRC-RICORD-1C subset from The Cancer Imaging Archive."

**Revisi:**
> D1–D3 were derived from version 5 of the COVID-19 Radiography Database (released 19 March 2022; https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database; academic, non-commercial use under the providers' terms). D1 comprises the Normal class and D3 the COVID class. D2 is an operational grouping of the Lung Opacity and Viral Pneumonia classes: Lung Opacity denotes radiographic opacity from the RSNA Pneumonia Detection Challenge, and Viral Pneumonia originates from a separate chest radiograph collection; neither label constitutes an etiologically confirmed non-COVID pneumonia. D4 is the MIDRC-RICORD-1C chest radiograph collection (361 subjects, 998 examinations; DOI 10.7937/91ah-v663; CC BY-NC 4.0), restricted to a locally converted PNG subset. Table 2 summarizes the domains.

---

## 2 — split per pasien, duplikasi, seed

**Kutipan:** "...partitioned by file path into 2,100 training, 450 validation, and 450 test images using seed 42. The five architectures shared these partitions. Patient identifiers and image-content similarity were not grouping criteria."

**Revisi — ganti dua kalimat terakhir:**
> Partitioning was performed on the file list with a fixed seed (42) at the image level rather than the patient level, because the source dataset publishes no patient identifiers; patient-level partitioning was therefore not possible for D1–D3. An exact-duplicate audit (MD5) of the 9,000 selected files identified 8,969 distinct images and 27 duplicate groups (31 redundant files), of which 10 groups (24 files) spanned partition boundaries and 4 test images were byte-identical to training images. These are pre-existing replicates in the source archive rather than sampling artefacts and affect 4 of 1,350 test images (0.30%), so the residual leakage does not change the reported conclusions but is disclosed here. D4 was reserved for external COVID-positive evaluation and shares no images with D1–D3. Table 3 summarizes the partitions.

---

## 3 — aturan inklusi D4, pasien unik

**Kutipan:** "The primary five-model evaluation and earlier budget-matched experiment used 360 D4 files matching "*_1.png". The three-scenario extension used 372 files identified through recursive PNG/JPG listing."

**Revisi:**
> D4 comprised the PNG conversions of the MIDRC-RICORD-1C chest radiographs available locally, selected as one image per subject. The primary five-model evaluation and the earlier budget-matched experiment used the 360 files carrying the `_1` suffix, which correspond to 360 distinct subjects (one subject lacked a `_1` image and was therefore not represented). The three-scenario extension used all 372 PNG files, covering 361 subjects, nine of whom contribute two to four images; images from the same subject are not independent in that extension. D4 shares no subject with D1–D3, which originate from a different collection and institution, so there is no cross-dataset contamination. Reported values are experiment-specific and are always accompanied by their sample size (360 or 372).

---

## 4 — beda A vs B

**Kutipan:** "A and B were domain-balanced random baselines; C used K-means selection based on a 16-bin intensity histogram and five intensity summary statistics, with cluster quotas and random supplementation."

**Verifikasi kode:** A (`PDARF_v7_ekstensi.ipynb` CELL 03a) dan B (CELL 03, `stratified_random_sampling`) sama-sama `random.shuffle` per domain lalu ambil 3.000 — logikanya identik, tidak ada kuota kelas. Komposisi D2 keduanya 82,8% Lung Opacity / 17,2% Viral. Hanya C yang memberi kuota per kelas (55,1/44,9). Klaim "stratified" tidak didukung kode.

**Revisi:**
> The sampling experiments used 3,000 images per source domain. Scenario A selected images by uniform random sampling within each domain, so the class composition of D2 followed its natural ratio (approximately 83% Lung Opacity and 17% Viral Pneumonia). Scenario B applied the same uniform random procedure and is retained as an independent control run; because its sampling logic is identical to A, the A–B contrast measures run-to-run variability rather than a class-balancing intervention. Scenario C allocated quotas per class before applying K-means on 21 radiomic features, which raised the Viral Pneumonia share of D2 to approximately 45%. Table 9 therefore compares three pipelines under their recorded training settings and source partitions, and the design does not isolate class balancing as a separate intervention (Montaha et al., 2022; Zhou & Sun, 2024).

**Revisi — Hasil, paragraf pembuka Table 9:**
> The ResNet-50 ablation compared uniform random selection (A), an independent repeat of random selection used as a control (B), and the proposed feature-aware K-means radiomic sampling (C). Because A and B share the same sampling logic, the A–B gap bounds run-to-run variability. Table 9 presents the results.

**Revisi — label baris Table 9:** "B: Stratified Random" → **"B: Random Sampling (Control Run)"**.

---

## 5 — KL simetris vs satu arah

**Kutipan:** "Because KL divergence is asymmetric, both directions were calculated and averaged using natural logarithms, as in Equation (3) (Kullback & Leibler, 1951)."

**Verifikasi:** Persamaan (3) menulis $D_{KL}(P\|Q)=\sum_{i=1}^{50}P_i\ln(P_i/Q_i)$ — satu arah. Kode `compute_kl` mengembalikan `scipy.stats.entropy(h1, h2)`, yaitu $D_{KL}(P\|Q)$ saja; tidak ada arah kedua atau perataan. Agregasi 2.048 dimensi memakai `.flatten()` — satu histogram 50 bin bersama, bukan per dimensi.

**Revisi:**
> KL divergence used the 2,048 deep features from the layer preceding the fully connected layer of a pretrained ResNet-50, the same backbone used for MMD. Activations from all 2,048 dimensions were pooled and summarized by a single shared 50-bin histogram per domain, smoothed with ε = 10⁻¹⁰ and normalized into a probability distribution. Divergence was computed in the direction $D_{KL}(P\|Q)$ using natural logarithms, as in Equation (3) (Kullback & Leibler, 1951). Because this quantity is asymmetric, Table 5 values are directional for the pair order listed and are compared only in magnitude across pairs.

---

## 6 — PCA/standardisasi/bandwidth/n MMD

**Kutipan:** "MMD used 2,048-dimensional ResNet-50 deep features, reduced to 32 principal components through principal component analysis (PCA) and standardized."

**Verifikasi (`compute_mmd_pca`):** 400 fitur diekstrak per domain, 200 gambar acak per domain dipakai (seed 42); PCA 32 komponen di-fit pada gabungan kedua domain; `StandardScaler` di-fit setelah PCA pada gabungan yang sama; bandwidth = median jarak kuadrat Euclidean seluruh pasangan gabungan; estimator V-statistik bias.

**Revisi:**
> MMD used 2,048-dimensional ResNet-50 deep features. For each domain pair, 200 images per domain were drawn at random (seed 42) from 400 extracted per domain; PCA with 32 components was fitted on the pooled 400-sample matrix, and the resulting scores were standardized using statistics of that same pooled matrix. Distributions were compared using an RBF kernel with bandwidth set by the median heuristic, that is, the median squared Euclidean distance over all pooled sample pairs, and squared MMD was estimated with the biased V-statistic, which retains within-domain diagonal terms (Gretton et al., 2012). Because PCA, scaling, and bandwidth are fitted on the pooled pair, MMD values are pair-specific and are not absolute distances comparable across pairs.

---

## 7 — presisi tautologis

**Status: OK** — kalimat "with COVID-class precision equal to one by dataset construction" dan $F1 = 2h/(1+h)$ sudah ada.

**Tambahan satu kalimat (setelah identitas F1):**
> D4 F1 values are therefore monotone transformations of the detection rate, reported only for comparability with the source metric; they are not independent evidence and do not constitute a positive predictive value.

---

## 8 — fitur global ≠ lesi

**Kutipan:** "Radiomic features were extracted without lung segmentation to characterize global texture rather than anatomy (Lambin et al., 2012)."

**Revisi — sisipkan setelah kalimat itu:**
> Because these descriptors are computed over the whole image, they are sensitive to background content, laterality markers, exposure and windowing, and acquisition device, and they neither localize nor grade lesions. A difference in global texture therefore cannot be read as a difference in disease extent.

---

## 9 — label operasional, standardisasi, seed

**Kutipan:** "...into three subgroups labeled by increasing mean Shannon entropy: Residual (lowest entropy and mean intensity), Transitional, and Acute (highest entropy)."

**Revisi — sisipkan setelahnya:**
> The 21 features were standardized on the 450 D3 test images before clustering; K-means used k = 3, seed 42, and 15 initializations, and subgroup labels were assigned post hoc by ascending mean Shannon entropy. Residual, Transitional, and Acute are therefore operational radiomic labels, not clinical severity grades, and no ordering by validated severity or by longitudinal recovery stage is implied.

---

## 10 — JSD: campuran + normalisasi

**Kutipan:** "JSD compares saliency and mask distributions using natural logarithms, with an upper bound of ln 2 ≈ 0.693, as in Equation (7)."

**Revisi:**
> JSD treats the saliency map $P_S$ and the lung mask $P_M$ as discrete probability distributions: each map is flattened, offset by 10⁻¹⁰, and divided by its own total, so that the binary lung mask becomes a uniform distribution over lung-field pixels. JSD is computed with natural logarithms against the mixture $P=(P_S+P_M)/2$, as in Equation (7), and is bounded above by $\ln 2 \approx 0.693$. Both IoU and JSD assess anatomical plausibility, that is, whether attention lies inside the lung fields, rather than pathological lesion localization.

---

## 11 — n = 1

**Kutipan (abstrak):** "...while explainability validation remains preliminary."

**Revisi:**
> Explainability was assessed as a single-case protocol demonstration (n = 1) that exposed attribution failures; it supports no inference about architecture ranking, population-level explanation quality, or clinical validity.

Diskusi dan Kesimpulan sudah menyebut n = 1 — tidak perlu diubah.

---

## 12 — Mean P(COVID) ≠ maks softmax

**Kutipan:** "...while mean maximum-softmax confidence decreased from 0.850–0.915 on source data to 0.638–0.786 on target data."

**Verifikasi:** `MIDRC_avg_conf` = `y_prob[:, covid_lbl].mean()` → rerata P(COVID-19), bukan maksimum softmax. Nilai 0.638–0.786 cocok dengan `eval_metrics.csv`.

**Revisi:**
> On D4, detection rate ranged from 0.675 for VGG-16 (243/360) to 0.847 for EfficientNet-B3 (305/360). The mean predicted COVID-19 probability tabulated in Table 7 fell to 0.638–0.786, compared with mean maximum-softmax confidence of 0.850–0.915 on the source test set. Because every D4 image is COVID-positive, the mean predicted COVID-19 probability is not a calibration measure: it is the average score assigned to the correct class.

---

## 13 — % reduksi ECE

**Status: OK.** Dihitung dari nilai sebelum pembulatan.

| Model | ECE mentah | ECE terkalibrasi | 1 − cal/raw | Tabel |
|---|---|---|---|---|
| ResNet-50 | 0.041001 | 0.013998 | 65,86% | 65.9% ✓ |
| DenseNet-121 | 0.078988 | 0.007615 | 90,36% | 90.4% ✓ |
| EfficientNet-B3 | 0.055885 | 0.013569 | 75,72% | 75.7% ✓ |
| VGG-16 | 0.058602 | 0.012049 | 79,44% | 79.4% ✓ |
| ViT-B/16 | 0.084511 | 0.022873 | 72,93% | 72.9% ✓ |

**Catatan kaki Table 8:**
> Relative reduction = (ECE_raw − ECE_calibrated)/ECE_raw computed from unrounded values.

---

## 14 — temperature fit di eval set

**Kutipan:** "...then decreased to 0.066 using a temperature fitted on the evaluation set."

**Revisi — sisipkan setelahnya:**
> This post-scaling value is retrospective: the temperature was fitted on the same D4 images on which it was evaluated, so it is an in-sample upper bound on what a single temperature can achieve and not an estimate of calibration transfer to an unseen institution. The primary five-model results avoid this by fitting T* on the validation partition only.

---

## 15 — 0,956 − 0,855

**Status: OK.** Nilai tak-terbulat: 0.955534 − 0.855366 = 0.100168 → 0.100. Selisih 0.101 muncul hanya bila memakai 0.956 dan 0.855 yang sudah dibulatkan.

**Catatan kaki Table 9:**
> Domain drop = Source F1 − D4 F1, computed from unrounded values.

---

## 16 — konfigurasi self-reference

**Kutipan:** "An additional GradientExplainer configuration with a self-reference background was evaluated across all five models."

**Verifikasi:** `shap.DeepExplainer` tidak pernah dipanggil. Yang dijalankan: (1) `GradientExplainer` dengan background mean-image untuk kelima model — inilah baris "SHAP (Deep)" di Table 12 (IoU 0.0000, JSD 0.4679); (2) `GradientExplainer` dengan 20 gambar D1 Normal untuk ResNet-50 dan DenseNet-121 — baris "SHAP (Gradient)". Konfigurasi self-reference sudah ada, hanya salah label.

**Revisi Table 12:** "SHAP (Deep)" → **"SHAP GradientExplainer (mean-image background)"**; "SHAP (Gradient)" → **"SHAP GradientExplainer (D1 Normal background)"**.

**Revisi — paragraf pembuka bagian XAI:**
> The XAI pipeline was evaluated on one D3 COVID-19 test image (n = 1) as a preliminary assessment. Grad-CAM was applied to all five backbones, and LIME to ResNet-50 and DenseNet-121. SHAP GradientExplainer was run with two backgrounds: a mean-image (self-reference) background for all five models, and a 20-image D1 Normal background for ResNet-50 and DenseNet-121. Attribution maps were compared with a lung mask using IoU and JSD, and faithfulness was assessed through insertion–deletion using AUIC and AUDC. Figure 9 presents the Grad-CAM maps, and Table 12 summarizes the metrics.

**Revisi — Diskusi, kalimat kedua batasan:**
> Second, GradientExplainer with the mean-image background produced identical IoU (0.000) and JSD (0.4679) for every model because thresholding at 0.5 × maximum yielded empty maps; this is an attribution failure of that configuration, not a measurement, and no interpretation is drawn from it.

---

## 17 — uji statistik pada test bocor

**Kutipan:** "...shared-set permutation results are not used to infer sampling superiority."

**Verifikasi:** 487 dari 1.350 gambar test-C (36,1%) ada di train-A (D1 79, D2 132, D3 276).

**Revisi — sisipkan setelah kalimat itu:**
> No inferential test is reported for the three-scenario comparison. The permutation test computed on C's test partition is not used because 487 of its 1,350 images (36.1%) were in A's training partition, which would inflate any apparent advantage of C. Only per-scenario point estimates with bootstrap confidence intervals are reported, and those intervals were computed on different partitions and are therefore not directly comparable.

---

## 18 — ucapan terima kasih ke penulis kedua

**Kutipan:** "The authors thank Dr. Ida Nurhaida, S.T., M.T., for her supervision and guidance, and the leadership and academic community of Universitas Pembangunan Jaya for their academic support."

**Status: AUTHOR.** Ida Nurhaida adalah penulis kedua; kontribusinya sudah tercakup di Author Contributions.

**Rekomendasi:**
> The authors thank the leadership and academic community of Universitas Pembangunan Jaya for institutional support.

---

## 19 — funding

**Status: AUTHOR.**

Tanpa dana eksternal:
> This research received no specific grant from any funding agency in the public, commercial, or not-for-profit sectors.

Dengan dana:
> This research was supported by [nama lembaga] under grant number [nomor].

---

## 20 — ethics

**Status: AUTHOR** (nomor/status komite etik), kerangka kalimat dapat dipakai sekarang.

**Revisi:**
> This study is a retrospective secondary analysis of fully de-identified, openly available imaging collections; no new human subjects were recruited and no identifiable private information was accessed. Ethics approval was therefore not required by [nama komite etik], in accordance with [peraturan/nomor]. The COVID-19 Radiography Database is distributed for academic, non-commercial use under the providers' terms, and MIDRC-RICORD-1C is distributed under CC BY-NC 4.0. Both collections are de-identified at source; no re-identification was attempted and no patient identifiers were processed.

---

## 21 — "Appendix" tidak ada

**Kutipan:** "Supporting materials are listed in the Appendix under their original file names."

**Verifikasi:** dokumen tidak memuat bagian Appendix. Repositori: `https://github.com/fikriaf/PDARF` (rilis `v1.0.0`).

**Revisi — ganti seluruh paragraf:**
> The source images were obtained from the COVID-19 Radiography Database (https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database) and MIDRC-RICORD-1C (DOI 10.7937/91ah-v663). Derived data, fixed train/validation/test splits, trained weights, and the analysis notebooks that reproduce every table and figure are archived at https://github.com/fikriaf/PDARF (release v1.0.0). The source collections are not redistributed and must be obtained from their providers under the respective terms.

---

## 22 — Cohen (1988)

**Status: OK.** Cohen (1988) adalah sumber definisi Cohen's *d* dan pooled standard deviation, dan dipakai persis untuk itu (post hoc klaster severity dan boundary analysis). Tidak ada pemakaian lain. Pertahankan.

---

## 23 — Mahalanobis

**Kutipan:** "Reprint of: Mahalanobis, P. C. (1936). (2018). Sankhya A, 80(Suppl. 1), 1–7."

**Verifikasi (Springer):** *Sankhya A* 80(Suppl. 1), 1–7; tanggal terbit volume 30 Desember 2018; online 29 Maret 2019.

**Revisi — daftar pustaka:**
> Mahalanobis, P. C. (2018). Reprint of: On the generalised distance in statistics. *Sankhya A, 80*(Suppl. 1), 1–7. https://doi.org/10.1007/s13171-019-00164-5

**Revisi — teks:** `("Reprint of: Mahalanobis," 2018)` → `(Mahalanobis, 2018)`.

---

## 24 — Sebastian (2012)

**Kutipan:** "...Grey level co-occurrence matrices: Generalisation and some new features. International Journal of Computer Science, Engineering and Information Technology (IJCSEIT), 2(2)."

**Verifikasi:** Crossref/OpenAlex → halaman **151–157**.

**Masalah:** naskah menyebut "GLCM homogeneity" (Metode severity) dan "local homogeneity proxy derived from adjacent-pixel intensity differences" (Metode radiomik). Kode menghitung `1/(1 + mean(dx²) + mean(dy²))` dari selisih piksel bertetangga — bukan GLCM, bukan inverse difference moment.

**Revisi — Metode radiomik:**
> ...a local homogeneity index derived from adjacent-pixel intensity differences, used as an indicator of texture regularity (Shannon, 1948).

**Revisi — Metode severity:**
> ...calculated Shannon entropy and a local homogeneity index, $1/(1+\overline{\Delta_x^2}+\overline{\Delta_y^2})$ where $\Delta_x$ and $\Delta_y$ are first differences between adjacent pixels, as scalar texture proxies...

**Revisi — daftar pustaka:**
> Sebastian, B., Unnikrishnan, A., & Balakrishnan, K. (2012). Grey level co-occurrence matrices: Generalisation and some new features. *International Journal of Computer Science, Engineering and Information Technology (IJCSEIT), 2*(2), 151–157. https://doi.org/10.5121/ijcseit.2012.2213
