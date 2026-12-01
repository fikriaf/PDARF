import os

file_path = "D:\\UPJ\\JURNAL SINTA (BARU)\\PRESENT.md"

with open(file_path, "r", encoding="utf-8") as f:
    content = f.read()

# Fix 1: Add Zhang and Karule to Gap 1 text
gap1_text_old = """**Thiam et al. (2023)** di *Frontiers in Artificial Intelligence* mengkonfirmasi bahwa distribusi shift lintas institusi pada chest X-ray adalah masalah nyata yang belum terpecahkan — dan sebagian besar peneliti mengabaikannya karena lebih fokus pada peningkatan akurasi di benchmark. **[10]**

---"""
gap1_text_new = """**Thiam et al. (2023)** di *Frontiers in Artificial Intelligence* mengkonfirmasi bahwa distribusi shift lintas institusi pada chest X-ray adalah masalah nyata yang belum terpecahkan — dan sebagian besar peneliti mengabaikannya karena lebih fokus pada peningkatan akurasi di benchmark. **[10]**

Ditambah lagi dengan riset paling mutakhir dari **Zhang et al. (2025)** dan **Karule et al. (2025)** yang mengusulkan algoritma adaptasi domain terbaru untuk chest X-ray, namun kembali hanya berfokus pada akurasi tanpa mengevaluasi bahaya *overconfidence* maupun validasi anatomis **[30][31]**.

---"""
content = content.replace(gap1_text_old, gap1_text_new)

# Fix 2: Reconstruct the Gap Table to include all 5 foundational papers
table_old = """### Tabel Research Gap — Berdasarkan 3 Jurnal Fondasi Terbaru

| Referensi | Fokus Penelitian | Keterbatasan (Gap) | Solusi PDARF |
|---|---|---|---|
| **Zhang et al. (2025) [30]** | Mengatasi *class shift* pada adaptasi domain *multi-source* chest X-ray menggunakan *Reweighted Matrix Matching*. | Hanya berfokus pada akurasi/AUC tanpa mengevaluasi bahaya *overconfidence* melalui *Expected Calibration Error* (ECE). | **Reliability-Centric**: Evaluasi ECE untuk menjamin reliabilitas klinis dan memitigasi *overconfidence*. |
| **Karule et al. (2025) [31]** | *Domain-Adversarial Transfer Learning* untuk mitigasi *domain shift* dan *label noise* pada klasifikasi TB dari chest X-ray. | Proses adaptasi domain tidak menyertakan validasi *Explainable AI* (XAI) multi-layer yang dipetakan langsung ke *ground truth* anatomis. | **Hierarchical Transparency**: Validasi multi-layer XAI (Grad-CAM, LIME, SHAP) terhadap anotasi radiologis pakar. |
| **Rajpoot et al. (2024) [6]** | Ensemble CNN + XAI (Grad-CAM, LIME, SHAP) untuk diagnosis COVID-19 dari CXR dan CT | Tidak mengkuantifikasi *distribution shift* secara matematis — model dievaluasi pada distribusi tunggal tanpa analisis pergeseran lintas domain | **Quantitative Shift Analysis**: Kuantifikasi FRD, MMD, KL khusus domain CXR Post-COVID |"""

table_new = """### Tabel Research Gap — Berdasarkan 5 Jurnal Fondasi Utama

| Referensi | Fokus Penelitian | Keterbatasan (Gap) | Solusi PDARF |
|---|---|---|---|
| **Musa et al. (2025) [2]** & **Zhang et al. (2025) [30]** | Mengatasi *domain shift* (lintas populasi & *multi-source*) pada chest X-ray. | Hanya mengukur Akurasi/AUC (90-96%). Tidak ada evaluasi kalibrasi (ECE) sehingga rentan *overconfident*. | **Reliability-Centric**: Mengevaluasi metrik ECE untuk menjamin reliabilitas klinis dan memitigasi *overconfidence*. |
| **Thiam et al. (2023) [10]** & **Karule et al. (2025) [31]** | Adaptasi domain (*unsupervised & adversarial transfer*) untuk klasifikasi chest X-ray. | Proses adaptasi domain bersifat *black-box* matematis tanpa validasi *Explainable AI* (XAI) multi-layer terhadap *ground truth* klinis. | **Hierarchical Transparency**: Memvalidasi keselarasan fitur secara anatomis melalui *Multi-layer* XAI (Grad-CAM, LIME, SHAP) terhadap anotasi pakar. |
| **Rajpoot et al. (2024) [6]** | Ensemble CNN + XAI (Grad-CAM, LIME, SHAP) untuk diagnosis COVID-19 dari CXR dan CT. | Tidak mengkuantifikasi besaran *distribution shift* secara matematis (FRD, MMD, KL Divergence) antar domain pneumonia. | **Quantitative Shift Analysis**: Mengkuantifikasi jarak *shift* secara presisi (FRD, MMD, KL) khusus untuk domain CXR Post-COVID. |"""
content = content.replace(table_old, table_new)

# Fix 3: Summary table row 1
summary_row_old = "| 1 | Model tidak diuji di kondisi klinis nyata | Guan & Liu (2022) [1]; Zhang et al. (2025) [30]; Karule et al. (2025) [31] |"
summary_row_new = "| 1 | Model tidak diuji di kondisi klinis nyata | Guan & Liu (2022) [1]; Musa et al. (2025) [2]; Thiam et al. (2023) [10]; Zhang et al. (2025) [30]; Karule et al. (2025) [31] |"
content = content.replace(summary_row_old, summary_row_new)

with open(file_path, "w", encoding="utf-8") as f:
    f.write(content)
