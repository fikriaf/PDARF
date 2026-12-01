# Repositori Penelitian PDARF

**Evaluation of Clinical AI Reliability in Pneumonia Detection Across Radiological Severity Spectrum and Data Distribution Shift Conditions**

| | |
|---|---|
| Penulis | Fikri Armia Fahmi (2023071018) |
| Pembimbing | Dr. Ida Nurhaida, S.T., M.T. |
| Program Studi | Informatika, Fakultas Teknologi dan Desain, Universitas Pembangunan Jaya |
| Luaran | Jurnal IPTEK bagi Masyarakat (J-IbM), Vol. 6 No. 2, 2026 |
| LoA | No. 2058/J-IbM.AIRA/YABS/XI/2026 — 16 November 2026 |

## Ringkasan

**PDARF** (*Post-COVID Distribution-Aware Reliability Framework*) mengukur keandalan model deteksi pneumonia pada citra *chest X-ray* saat tingkat keparahan radiologis dan distribusi data berubah.

| Aspek | Isi |
|---|---|
| Domain sumber | D1 Normal · D2 Non-COVID Pneumonia · D3 COVID-19 akut (COVID-19 Radiography Database) |
| Domain target | D4 MIDRC-RICORD-1C (lintas institusi, TCIA) |
| Model | ResNet-50, DenseNet-121, EfficientNet-B3, VGG-16, ViT-B/16 |
| Ukuran pergeseran | Fréchet Radiomic Distance (FRD), KL Divergence, MMD — 6 pasangan domain |
| Keandalan | Kalibrasi (ECE + temperature scaling), ablasi sampling, *proxy severity*, XAI (Grad-CAM, LIME, SHAP, insertion/deletion) |

## Struktur

Susunan mengikuti alur penelitian: naskah → tinjauan pustaka → data → kode → hasil → model → verifikasi.

| Folder | Isi |
|---|---|
| `1_Naskah_Publikasi/` | Artikel J-IbM (PDF, DOCX), LoA, catatan revisi, Lampiran 1–4, 27 figur naskah (`figur-naskah/`), draf naskah |
| `2_Tinjauan_Pustaka/` | Artikel rujukan, artikel analisis gap, contoh format SINTA-1, skrip pencarian literatur (SLR) |
| `3_Dataset/` | Metadata + manifest, split domain utama (9.000 citra), split ablasi (9.000 citra), PNG MIDRC 299×299, arsip dataset COVID-19 Radiography |
| `4_Kode_Eksperimen/` | Notebook utama v6 & ekstensi v7, riwayat notebook, pipeline 5 tahap + konversi DICOM, skrip analisis & pembuat figur |
| `5_Hasil_Eksperimen/` | `utama-v6/` (49 berkas) dan `ekstensi-v7/` (10 berkas): figur, tabel metrik, ringkasan |
| `6_Model/` | 5 bobot model utama (`.pth`) + 2 bobot ablasi |
| `7_Verifikasi_Hasil/` | `AUDIT_FACTS.md`, logit kalibrasi per model, DeLong terkoreksi 10 pasangan, metrik klaster, log hitung ulang |

## Data dan Model

Citra, arsip dataset, dan bobot model tidak masuk riwayat git (batas 100 MB/berkas). Semuanya tersedia di halaman **Releases**:

**[Unduh data dan model →](https://github.com/fikriaf/Penelitian-Karya-Akhir-Fikri/releases/tag/v1.0.0)**

| Aset | Ukuran | Isi |
|---|---|---|
| `resnet50_best.pth` · `densenet121_best.pth` · `efficientnet_b3_best.pth` · `vgg16_best.pth` · `vit_b_16_best.pth` | 1,0 GB | Bobot model utama (v6) |
| `resnet50_kmeans.pth` · `resnet50_random.pth` | 188 MB | Bobot ablasi sampling |
| `split-domain-utama.zip` | 314 MB | Split utama: train 6.300 / val 1.350 / test 1.350 |
| `split-ablasi.zip` | 313 MB | Split ablasi random sampling |
| `MIDRC_PNG_299x299.zip` | 15 MB | Domain target D4, PNG 299×299 (CC BY-NC 4.0) |

```bash
gh release download v1.0.0 --pattern '*.pth' --dir 6_Model
gh release download v1.0.0 --pattern '*.zip' --dir 3_Dataset
```

Dataset sumber D1–D3 tidak didistribusikan di sini (lisensi penulis asli). Unduh dari [Kaggle](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database).

## Hasil Utama

Domain sumber (test set seimbang, 1.350 citra) dan deteksi COVID pada domain target D4 (*n* = 360):

| Model | F1 sumber | MCC sumber | AUC sumber | ECE mentah → terkalibrasi | Hit rate D4 |
|---|---|---|---|---|---|
| ResNet-50 | 0,956 | 0,934 | 0,991 | 0,041 → 0,014 | 0,758 |
| DenseNet-121 | 0,939 | 0,909 | 0,990 | 0,079 → 0,008 | 0,714 |
| EfficientNet-B3 | **0,962** | **0,944** | **0,993** | 0,056 → 0,014 | **0,847** |
| VGG-16 | 0,951 | 0,926 | 0,991 | 0,059 → 0,012 | 0,675 |
| ViT-B/16 | 0,924 | 0,886 | 0,989 | 0,085 → 0,023 | 0,814 |

Ablasi strategi sampling (ResNet-50, F1 sumber): Random 0,889 · Stratified 0,908 · K-Means radiomik **0,956**.

Pasangan D3 ↔ D4 memiliki FRD terbesar (0,0349) tetapi MMD terkecil (0,0210).

## Alur Kerja

1. Siapkan data: `3_Dataset/` (unduh DICOM MIDRC dari TCIA, DOI 10.7937/91ah-v663).
2. Konversi: `4_Kode_Eksperimen/pipeline/convert_dicom.py`.
3. Pipeline: `01_data_split.py` → `02_quantify_shift.py` → `03_train_models.py` → `04_evaluate_metrics.py` → `05_xai_analysis.py`.
4. Eksperimen lengkap: `4_Kode_Eksperimen/notebook/PDARF_v6_utama.ipynb`, lalu `PDARF_v7_ekstensi.ipynb`.
5. Figur naskah: skrip di `4_Kode_Eksperimen/analisis/gambar/`.
6. Verifikasi: `7_Verifikasi_Hasil/` — bila teks naskah bertentangan dengan `AUDIT_FACTS.md`, berkas tersebut yang berlaku.

## Catatan

- Skrip `pipeline/` dan `analisis/` memakai path absolut ke `D:\UPJ\SEM 7\Tugas Akhir\...`; sesuaikan `ROOT` di setiap skrip bila dipindahkan.
- D4 bersifat *single-class*: F1, specificity, PPV, MCC, AUC, dan kappa tidak valid di D4. Gunakan hit rate.
- Metrik XAI dihitung pada satu citra (*n* = 1) — studi kasus, bukan estimasi populasi.

## Sitasi

> Fahmi, F. A., & Nurhaida, I. (2026). Evaluation of Clinical AI Reliability in Pneumonia Detection Across Radiological Severity Spectrum and Data Distribution Shift Conditions. *Jurnal IPTEK bagi Masyarakat*, 6(2).

## Lisensi

| Komponen | Lisensi |
|---|---|
| Kode (`4_Kode_Eksperimen/`) | MIT |
| Artikel, figur, draf naskah | CC BY-NC-SA 4.0 (sama dengan J-IbM) |
| Dataset | Lisensi asal: MIDRC CC BY-NC 4.0; COVID-19 Radiography Database © penulis asli |

Rincian dan atribusi wajib: [`LICENSE.md`](LICENSE.md).
