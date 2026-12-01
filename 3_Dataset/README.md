# 3_Dataset

Data penelitian. Metadata dan manifest di-push ke git; citra dan arsip tersedia di [Releases v1.0.0](https://github.com/fikriaf/Penelitian-Karya-Akhir-Fikri/releases/tag/v1.0.0).

| Path | Status | Isi |
|---|---|---|
| `metadata/COVID19_Radiography_metadata/` | di-push | Metadata per kelas + README asli dataset |
| `metadata/MIDRC-RICORD-1c-manifest-Jan-2021-nbia-digest.xlsx` | di-push | Manifest koleksi MIDRC (NBIA digest) |
| `metadata/MIDRC-RICORD-1C_download-manifest.csv` | di-push | Manifest unduhan per studi/seri DICOM (1.241 studi) |
| `split-domain-utama/` | Release (`split-domain-utama.zip`) | Split utama v6: train 6.300 / val 1.350 / test 1.350, domain D1–D3 |
| `split-ablasi/random_split/` | Release (`split-ablasi.zip`) | Split ablasi random sampling |
| `midrc-png-299x299/MIDRC_PNG_299x299.zip` | Release | Domain target D4, PNG 299×299 |
| `covid19-radiography-dataset.zip` | Release | Dataset sumber D1–D3 (817 MB) |

## Sumber

**COVID-19 Radiography Database** — domain D1–D3.
Chowdhury et al. (2020), IEEE Access 8:132665–132676; Rahman et al. (2020), arXiv:2012.02238.
Kelas asli: COVID-19 (3.616), Normal (10.192), Lung Opacity (6.012), Viral Pneumonia (1.345).
Pemetaan: D1 Normal · D2 Non-COVID Pneumonia (Lung Opacity + Viral Pneumonia) · D3 COVID-19.

**MIDRC-RICORD-1C** — domain target D4.
DOI [10.7937/91ah-v663](https://doi.org/10.7937/91ah-v663) · <https://www.cancerimagingarchive.net/collection/midrc-ricord-1c/>
361 subjek, modalitas CR/DX, seluruhnya COVID-19 positif (*single-class*).

## Praproses

1. Unduh DICOM MIDRC sesuai `metadata/MIDRC-RICORD-1C_download-manifest.csv`.
2. Konversi ke PNG 299×299: `../4_Kode_Eksperimen/pipeline/convert_dicom.py`.
3. Split domain dan pengukuran shift: `01_data_split.py`, `02_quantify_shift.py`.

## Catatan

D4 *single-class*: F1, specificity, PPV, MCC, AUC, dan kappa tidak valid di D4. Lihat `../7_Verifikasi_Hasil/AUDIT_FACTS.md`.
