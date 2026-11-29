# 🩺 Clinical Decision Support System: Prediksi Readmisi Pasien Diabetes (< 30 Hari)

Aplikasi *Clinical Decision Support System* (CDSS) berbasis *Machine Learning* (LightGBM) untuk membantu Apoteker Klinis memprioritaskan pasien diabetes yang membutuhkan pendampingan farmakoterapi intensif sebelum pemulangan (*discharge planning*).

## 🎯 Ringkasan Proyek
- **Dataset:** 69.970 pasien diabetes unik (*index encounter* dari 101.766 catatan rawat inap UCI Diabetes 130-US Hospitals, prevalensi readmisi < 30 hari = 8,97%).
- **Model Utama:** LightGBM Classifier dengan *Optimal Clinical Threshold* **0,4876** (Sensitivitas / *Recall* **60,00%** dan *Clinical Lift* **1,43x** dibanding skrining acak).
- **Fitur Utama Aplikasi:**
  1. **Cek Satu Pasien:** Simulasi profil klinis & terapi obat pasien dengan interpretasi faktor pendorong risiko dan rekomendasi intervensi apoteker klinis.
  2. **Cek Banyak Pasien (Batch CSV):** Skrining massal daftar pasien pulang harian berdasarkan urutan prioritas risiko.

## 📁 Struktur Direktori
- `app.py` — Aplikasi utama Streamlit Dashboard.
- `readmission_lgbm_clinical_v1.joblib` — Model terlatih & *threshold* klinis.
- `artifacts/` — *Scaler*, daftar kolom fitur (`feature_columns.pkl`), dan daftar kolom numerik (`num_cols.pkl`).
- `01_eda_audit_data.ipynb`, `02_preprocessing_feature_engineering.ipynb`, `03_modeling_evaluasi.ipynb` — *Notebook* alur kerja CRISP-DM lengkap.
