import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

# ==============================================================================
# 1. KONFIGURASI HALAMAN & TEMA KLINIKAL MODERN
# ==============================================================================
st.set_page_config(
    page_title="Asisten Skrining Pasien Diabetes",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
        color: #1E293B;
    }

    /* Latar belakang utama lembut */
    .stApp {
        background-color: #F4F9F9;
    }

    /* Hero Banner Klinikal */
    .clinical-hero {
        background: linear-gradient(135deg, #0B5E63 0%, #118A8E 60%, #1CA39E 100%);
        padding: 26px 32px;
        border-radius: 16px;
        color: #FFFFFF;
        margin-bottom: 22px;
        box-shadow: 0 10px 25px rgba(11, 94, 99, 0.18);
    }
    .clinical-hero h1 {
        color: #FFFFFF !important;
        font-size: 1.85rem;
        font-weight: 800;
        margin: 0 0 6px 0;
        letter-spacing: -0.02em;
    }
    .clinical-hero p {
        color: #E0F5F4;
        font-size: 1.0rem;
        margin: 0;
        line-height: 1.5;
    }
    .badge-pill {
        display: inline-block;
        background: rgba(255, 255, 255, 0.18);
        color: #FFFFFF;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-bottom: 10px;
    }

    /* Kartu Form & Konten */
    .clean-card {
        background-color: #FFFFFF;
        padding: 20px 22px;
        border-radius: 14px;
        border: 1px solid #DCEAEA;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
        margin-bottom: 16px;
    }
    .card-title {
        color: #0B5E63;
        font-size: 1.05rem;
        font-weight: 700;
        margin-bottom: 12px;
        display: flex;
        align-items: center;
        gap: 8px;
    }

    /* Kartu Hasil Risiko */
    .result-danger {
        background: linear-gradient(135deg, #FFF5F5 0%, #FFE8E8 100%);
        border: 1.5px solid #F5A3A3;
        border-left: 8px solid #D9383A;
        padding: 22px;
        border-radius: 14px;
        margin-bottom: 16px;
    }
    .result-danger h3 {
        color: #9B1C1E !important;
        margin: 0 0 8px 0;
        font-weight: 800;
        font-size: 1.3rem;
    }
    .result-danger p {
        color: #7F1D1D;
        margin: 0;
        font-size: 0.96rem;
        line-height: 1.55;
    }

    .result-safe {
        background: linear-gradient(135deg, #F0FDF9 0%, #DCFCE7 100%);
        border: 1.5px solid #86EFAC;
        border-left: 8px solid #15803D;
        padding: 22px;
        border-radius: 14px;
        margin-bottom: 16px;
    }
    .result-safe h3 {
        color: #14532D !important;
        margin: 0 0 8px 0;
        font-weight: 800;
        font-size: 1.3rem;
    }
    .result-safe p {
        color: #166534;
        margin: 0;
        font-size: 0.96rem;
        line-height: 1.55;
    }

    /* Kotak Langkah Tindakan */
    .action-item {
        background-color: #F8FCFC;
        border: 1px solid #D5ECEC;
        border-left: 4px solid #0E7C82;
        padding: 12px 15px;
        border-radius: 10px;
        margin-bottom: 10px;
        font-size: 0.94rem;
        line-height: 1.5;
    }

    /* Tombol Utama */
    div.stButton > button[kind="primary"], div.stFormSubmitButton > button {
        background: linear-gradient(135deg, #0B5E63 0%, #118A8E 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 0.65rem 1.2rem !important;
        font-weight: 700 !important;
        font-size: 1rem !important;
        box-shadow: 0 4px 12px rgba(17, 138, 142, 0.25) !important;
    }
    div.stFormSubmitButton > button:hover {
        opacity: 0.94;
    }

    /* Tab Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        background-color: #E6F2F2;
        padding: 6px;
        border-radius: 12px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 18px;
        font-weight: 600;
        color: #0B5E63;
    }
    .stTabs [aria-selected="true"] {
        background-color: #FFFFFF !important;
        color: #0B5E63 !important;
        box-shadow: 0 2px 6px rgba(0,0,0,0.06);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# 2. PEMUATAN MODEL & KOMPONEN PREDIKSI
# ==============================================================================
@st.cache_resource
def load_clinical_artifacts():
    model_paths = [
        "readmission_lgbm_clinical_v1.joblib",
        os.path.join("artifacts", "best_model_artifact.pkl"),
    ]
    raw_artifact = None
    loaded_model_path = None
    for path in model_paths:
        if os.path.exists(path):
            raw_artifact = joblib.load(path)
            loaded_model_path = path
            break

    if raw_artifact is None:
        raise FileNotFoundError("File model tidak ditemukan di folder proyek.")

    default_threshold = 0.4876
    if isinstance(raw_artifact, dict):
        model = (
            raw_artifact.get("model")
            or raw_artifact.get("best_model")
            or raw_artifact.get("estimator")
        )
        threshold = float(
            raw_artifact.get("optimal_threshold")
            or raw_artifact.get("threshold")
            or default_threshold
        )
    else:
        model = raw_artifact
        threshold = default_threshold

    def load_pkl(filename):
            path_sub = os.path.join("artifacts", filename)
            return joblib.load(path_sub if os.path.exists(path_sub) else filename)
    
    feature_columns = load_pkl("feature_columns.pkl")
    num_cols = load_pkl("num_cols.pkl")
    scaler = load_pkl("scaler.pkl")
    
    return model, threshold, feature_columns, num_cols, scaler, loaded_model_path


try:
    (
        model,
        OPTIMAL_THRESHOLD,
        FEATURE_COLUMNS,
        NUM_COLS,
        SCALER,
        MODEL_PATH,
    ) = load_clinical_artifacts()
except Exception as e:
    st.error(f"Gagal memuat sistem: {e}")
    st.stop()


# ==============================================================================
# 3. KAMUS PENERJEMAH NAMA FITUR KE BAHASA SEDERHANA
# ==============================================================================
HUMAN_FEATURE_LABELS = {
    "number_inpatient": "Riwayat rawat inap 1 tahun terakhir",
    "number_emergency": "Riwayat masuk IGD 1 tahun terakhir",
    "number_outpatient": "Riwayat kontrol rawat jalan",
    "total_visits": "Total kunjungan RS setahun terakhir",
    "total_prior_visits": "Total kunjungan RS setahun terakhir",
    "time_in_hospital": "Lama hari dirawat saat ini",
    "num_medications": "Banyaknya jenis obat yang diminum",
    "is_polypharmacy": "Minum banyak obat sekaligus (≥5 obat)",
    "polypharmacy": "Minum banyak obat sekaligus (≥5 obat)",
    "num_lab_procedures": "Banyaknya pemeriksaan laboratorium",
    "num_procedures": "Banyaknya tindakan medis",
    "number_diagnoses": "Banyaknya penyakit penyerta (komorbid)",
    "num_antidiabetic_meds": "Jumlah obat diabetes yang dipakai",
    "active_med_count": "Jumlah obat diabetes yang dipakai",
    "num_med_changes": "Frekuensi perubahan dosis obat",
    "med_change_count": "Frekuensi perubahan dosis obat",
    "age_num": "Faktor usia pasien",
    "age_numeric": "Faktor usia pasien",
    "age_midpoint": "Faktor usia pasien",
    "insulin_Up": "Dosis insulin baru dinaikkan",
    "insulin_Down": "Dosis insulin baru diturunkan",
    "insulin_Steady": "Dosis insulin tetap",
    "insulin_No": "Tidak memakai insulin",
    "change_Ch": "Ada perubahan resep obat saat rawat",
    "diabetesMed_Yes": "Mendapat obat diabetes rutin",
    "A1Cresult_>8": "Hasil gula darah 3 bulan (HbA1c) > 8%",
    "A1Cresult_>7": "Hasil gula darah 3 bulan (HbA1c) > 7%",
    "A1Cresult_Norm": "Hasil HbA1c terkontrol normal",
    "diag_1_Circulatory": "Penyakit utama: Jantung & Pembuluh Darah",
    "diag_1_Diabetes": "Penyakit utama: Komplikasi Diabetes",
    "diag_1_Respiratory": "Penyakit utama: Saluran Pernapasan",
    "diag_1_Digestive": "Penyakit utama: Saluran Pencernaan",
}


def translate_feature_name(raw_name: str) -> str:
    if raw_name in HUMAN_FEATURE_LABELS:
        return HUMAN_FEATURE_LABELS[raw_name]
    cleaned = (
        raw_name.replace("diag_1_group_", "Penyakit utama: ")
        .replace("diag_1_", "Penyakit utama: ")
        .replace("age_", "Kelompok usia ")
        .replace("gender_", "Jenis kelamin: ")
        .replace("_", " ")
    )
    return cleaned


# ==============================================================================
# 4. PIPELINE PENGOLAHAN DATA PASIEN
# ==============================================================================
def build_patient_feature_vector(patient_input: dict) -> pd.DataFrame:
    row = {col: 0.0 for col in FEATURE_COLUMNS}

    numeric_mapping = {
        "time_in_hospital": patient_input["time_in_hospital"],
        "num_lab_procedures": patient_input["num_lab_procedures"],
        "num_procedures": patient_input["num_procedures"],
        "num_medications": patient_input["num_medications"],
        "number_outpatient": patient_input["number_outpatient"],
        "number_emergency": patient_input["number_emergency"],
        "number_inpatient": patient_input["number_inpatient"],
        "number_diagnoses": patient_input["number_diagnoses"],
        "total_visits": (
            patient_input["number_outpatient"]
            + patient_input["number_emergency"]
            + patient_input["number_inpatient"]
        ),
        "total_prior_visits": (
            patient_input["number_outpatient"]
            + patient_input["number_emergency"]
            + patient_input["number_inpatient"]
        ),
        "num_antidiabetic_meds": patient_input["num_antidiabetic_meds"],
        "active_med_count": patient_input["num_antidiabetic_meds"],
        "num_med_changes": patient_input["num_med_changes"],
        "med_change_count": patient_input["num_med_changes"],
        "is_polypharmacy": 1.0 if patient_input["num_medications"] >= 5 else 0.0,
        "polypharmacy": 1.0 if patient_input["num_medications"] >= 5 else 0.0,
        "age_num": patient_input["age_numeric"],
        "age_numeric": patient_input["age_numeric"],
        "age_midpoint": patient_input["age_numeric"],
    }
    for col_name, val in numeric_mapping.items():
        if col_name in row:
            row[col_name] = float(val)

    binary_flags = {
        "change_Ch": 1.0 if patient_input["med_changed"] else 0.0,
        "change_1": 1.0 if patient_input["med_changed"] else 0.0,
        "change": 1.0 if patient_input["med_changed"] else 0.0,
        "diabetesMed_Yes": 1.0 if patient_input["diabetes_med"] else 0.0,
        "diabetesMed_1": 1.0 if patient_input["diabetes_med"] else 0.0,
        "diabetesMed": 1.0 if patient_input["diabetes_med"] else 0.0,
    }
    for col_name, val in binary_flags.items():
        if col_name in row:
            row[col_name] = float(val)

    categorical_selections = [
        f"gender_{patient_input['gender']}",
        f"age_{patient_input['age_bracket']}",
        f"insulin_{patient_input['insulin']}",
        f"A1Cresult_{patient_input['a1c']}",
        f"max_glu_serum_{patient_input['glu_serum']}",
        f"diag_1_{patient_input['diag_1']}",
        f"diag_1_group_{patient_input['diag_1']}",
        f"primary_diag_{patient_input['diag_1']}",
    ]
    for candidate in categorical_selections:
        if candidate in row:
            row[candidate] = 1.0

    df_single = pd.DataFrame([row], columns=FEATURE_COLUMNS)
    valid_num_cols = [c for c in NUM_COLS if c in df_single.columns]
    if valid_num_cols:
        df_single[valid_num_cols] = SCALER.transform(df_single[valid_num_cols])

    return df_single


def compute_simple_drivers(model, X_row: pd.DataFrame) -> pd.DataFrame:
    try:
        import shap

        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(X_row)
        vals = shap_vals[1][0] if isinstance(shap_vals, list) else shap_vals[0]
    except Exception:
        vals = model.predict(X_row, pred_contrib=True)[0][:-1]

    df_c = pd.DataFrame(
        {
            "Fitur_Asli": X_row.columns,
            "Penjelasan": [translate_feature_name(c) for c in X_row.columns],
            "Dampak": vals,
            "Kekuatan": np.abs(vals),
        }
    )
    # Gabungkan label bahasa manusia yang sama agar tidak duplikat di grafik
    df_grouped = (
        df_c.groupby("Penjelasan", as_index=False)
        .agg({"Dampak": "sum"})
        .assign(Kekuatan=lambda d: d["Dampak"].abs())
        .sort_values("Kekuatan", ascending=False)
    )
    return df_grouped


# ==============================================================================
# 5. STATE PRESET CONTOH PASIEN (MEMUDAHKAN SIMULASI 1 KLIK)
# ==============================================================================
if "preset" not in st.session_state:
    st.session_state.preset = "high"

PRESET_DATA = {
    "high": {
        "gender": "Perempuan",
        "age_idx": 6,  # [60-70)
        "inpatient": 2,
        "emergency": 1,
        "outpatient": 2,
        "los": 6,
        "diag_idx": 0,  # Jantung
        "n_diag": 8,
        "n_lab": 54,
        "n_proc": 2,
        "n_meds": 18,
        "dm_med": True,
        "insulin_idx": 2,  # Naik
        "n_dm_med": 2,
        "n_change": 2,
        "med_changed": True,
        "a1c_idx": 3,  # >8
        "glu_idx": 2,  # >200
    },
    "low": {
        "gender": "Laki-laki",
        "age_idx": 4,  # [40-50)
        "inpatient": 0,
        "emergency": 0,
        "outpatient": 0,
        "los": 2,
        "diag_idx": 1,  # Diabetes
        "n_diag": 3,
        "n_lab": 25,
        "n_proc": 0,
        "n_meds": 4,
        "dm_med": True,
        "insulin_idx": 0,  # Tidak pakai
        "n_dm_med": 1,
        "n_change": 0,
        "med_changed": False,
        "a1c_idx": 1,  # Normal
        "glu_idx": 1,  # Normal
    },
}

# ==============================================================================
# 6. HEADER UTAMA (HERO BANNER)
# ==============================================================================
st.markdown(
    """
    <div class="clinical-hero">
        <div class="badge-pill">🩺 PANDUAN PULANG PASIEN DIABETES • FARMASI KLINIS</div>
        <h1>Cek Risiko Pasien Kembali Masuk RS (&lt; 30 Hari)</h1>
        <p>Bantu apoteker memilah pasien diabetes yang butuh pendampingan obat ekstra sebelum pulang ke rumah,
        agar gula darah tetap stabil dan pasien tidak perlu kembali dirawat dalam waktu dekat.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# 7. TAB NAVIGASI SEDERHANA
# ==============================================================================
tab1, tab2, tab3 = st.tabs(
    [
        "👤 Cek Satu Pasien",
        "📋 Cek Banyak Pasien (Upload File)",
        "ℹ️ Cara Kerja & Info Model",
    ]
)

# ------------------------------------------------------------------------------
# TAB 1: CEK SATU PASIEN
# ------------------------------------------------------------------------------
with tab1:
    # Baris tombol cepat untuk simulasi
    p_col1, p_col2, p_col3 = st.columns([1.4, 1, 1])
    with p_col1:
        st.markdown("**Isi kondisi pasien di bawah ini, atau coba contoh cepat:**")
    with p_col2:
        if st.button("🔴 Coba Contoh Pasien Berisiko", use_container_width=True):
            st.session_state.preset = "high"
            st.rerun()
    with p_col3:
        if st.button("🟢 Coba Contoh Pasien Aman", use_container_width=True):
            st.session_state.preset = "low"
            st.rerun()

    cur = PRESET_DATA[st.session_state.preset]

    with st.form("form_pasien_simple"):
        c1, c2, c3 = st.columns(3)

        # KARTU 1: PROFIL & RIWAYAT KE RS
        with c1:
            st.markdown(
                '<div class="clean-card"><div class="card-title">1️⃣ Profil & Riwayat ke RS</div>',
                unsafe_allow_html=True,
            )
            gender_label = st.selectbox(
                "Jenis Kelamin",
                ["Perempuan", "Laki-laki"],
                index=0 if cur["gender"] == "Perempuan" else 1,
            )
            gender_val = "Female" if gender_label == "Perempuan" else "Male"

            age_options = {
                "Anak (< 10 tahun)": ("[0-10)", 5),
                "Remaja (10–19 tahun)": ("[10-20)", 15),
                "Dewasa Muda (20–29 tahun)": ("[20-30)", 25),
                "Dewasa (30–39 tahun)": ("[30-40)", 35),
                "Dewasa (40–49 tahun)": ("[40-50)", 45),
                "Pra-Lansia (50–59 tahun)": ("[50-60)", 55),
                "Lansia (60–69 tahun)": ("[60-70)", 65),
                "Lansia (70–79 tahun)": ("[70-80)", 75),
                "Lansia (80–89 tahun)": ("[80-90)", 85),
                "Lansia (≥ 90 tahun)": ("[90-100)", 95),
            }
            age_labels = list(age_options.keys())
            selected_age_label = st.selectbox(
                "Rentang Usia Pasien", age_labels, index=cur["age_idx"]
            )
            age_bracket, age_numeric = age_options[selected_age_label]

            number_inpatient = st.number_input(
                "Berapa kali dirawat inap setahun terakhir?",
                min_value=0,
                max_value=30,
                value=cur["inpatient"],
                help="Riwayat rawat inap sebelumnya adalah salah satu penanda risiko terkuat.",
            )
            number_emergency = st.number_input(
                "Berapa kali masuk IGD setahun terakhir?",
                min_value=0,
                max_value=30,
                value=cur["emergency"],
            )
            number_outpatient = st.number_input(
                "Berapa kali kontrol poli setahun terakhir?",
                min_value=0,
                max_value=50,
                value=cur["outpatient"],
            )
            st.markdown("</div>", unsafe_allow_html=True)

        # KARTU 2: KONDISI PERAWATAN SAAT INI
        with c2:
            st.markdown(
                '<div class="clean-card"><div class="card-title">2️⃣ Perawatan Saat Ini</div>',
                unsafe_allow_html=True,
            )
            time_in_hospital = st.slider(
                "Sudah berapa hari dirawat?",
                min_value=1,
                max_value=14,
                value=cur["los"],
            )
            diag_options = {
                "Jantung & Pembuluh Darah": "Circulatory",
                "Komplikasi Diabetes Langsung": "Diabetes",
                "Saluran Pernapasan / Paru": "Respiratory",
                "Saluran Pencernaan": "Digestive",
                "Cedera / Patah Tulang": "Injury",
                "Otot & Sendi": "Musculoskeletal",
                "Ginjal & Saluran Kemih": "Genitourinary",
                "Tumor / Kanker": "Neoplasms",
                "Keluhan Lainnya": "Other",
            }
            diag_labels = list(diag_options.keys())
            selected_diag_label = st.selectbox(
                "Alasan Utama Pasien Dirawat", diag_labels, index=cur["diag_idx"]
            )
            diag_1 = diag_options[selected_diag_label]

            number_diagnoses = st.number_input(
                "Total jumlah diagnosis penyakit (komorbid)",
                min_value=1,
                max_value=16,
                value=cur["n_diag"],
            )
            num_lab_procedures = st.number_input(
                "Jumlah cek laboratorium selama dirawat",
                min_value=1,
                max_value=132,
                value=cur["n_lab"],
            )
            num_procedures = st.number_input(
                "Jumlah tindakan medis / operasi kecil",
                min_value=0,
                max_value=6,
                value=cur["n_proc"],
            )
            st.markdown("</div>", unsafe_allow_html=True)

        # KARTU 3: OBAT-OBATAN & GULA DARAH
        with c3:
            st.markdown(
                '<div class="clean-card"><div class="card-title">3️⃣ Obat & Hasil Gula Darah</div>',
                unsafe_allow_html=True,
            )
            num_medications = st.number_input(
                "Total seluruh jenis obat yang diberikan",
                min_value=1,
                max_value=81,
                value=cur["n_meds"],
                help="Termasuk obat diabetes, jantung, lambung, vitamin, dll.",
            )
            dm_med_choice = st.radio(
                "Dapat obat penurun gula darah?",
                ["Ya", "Tidak"],
                index=0 if cur["dm_med"] else 1,
                horizontal=True,
            )
            diabetes_med = dm_med_choice == "Ya"

            insulin_options = {
                "Tidak pakai insulin": "No",
                "Pakai insulin (dosis tetap)": "Steady",
                "Pakai insulin (dosis baru dinaikkan)": "Up",
                "Pakai insulin (dosis baru diturunkan)": "Down",
            }
            insulin_labels = list(insulin_options.keys())
            selected_insulin_label = st.selectbox(
                "Status Pemakaian Insulin", insulin_labels, index=cur["insulin_idx"]
            )
            insulin = insulin_options[selected_insulin_label]

            num_antidiabetic_meds = st.number_input(
                "Jumlah jenis obat khusus diabetes",
                min_value=0,
                max_value=6,
                value=cur["n_dm_med"],
            )
            num_med_changes = st.number_input(
                "Berapa obat yang dosisnya diubah saat rawat?",
                min_value=0,
                max_value=5,
                value=cur["n_change"],
            )
            med_changed = num_med_changes > 0 or insulin in ["Up", "Down"]

            a1c_options = {
                "Tidak diperiksa": "None",
                "Normal (< 7%)": "Norm",
                "Agak Tinggi (> 7%)": ">7",
                "Tinggi / Tidak Terkontrol (> 8%)": ">8",
            }
            a1c_labels = list(a1c_options.keys())
            a1c = a1c_options[
                st.selectbox("Hasil HbA1c (Gula 3 Bulan)", a1c_labels, index=cur["a1c_idx"])
            ]

            glu_options = {
                "Tidak diperiksa": "None",
                "Normal": "Norm",
                "Tinggi (> 200 mg/dL)": ">200",
                "Sangat Tinggi (> 300 mg/dL)": ">300",
            }
            glu_labels = list(glu_options.keys())
            glu_serum = glu_options[
                st.selectbox("Gula Darah Sewaktu Tertinggi", glu_labels, index=cur["glu_idx"])
            ]
            st.markdown("</div>", unsafe_allow_html=True)

        submitted = st.form_submit_button(
            "🔍 Periksa Risiko Pasien Sekarang", use_container_width=True
        )

    # ==========================================================================
    # TAMPILAN HASIL ANALISIS (MUDAH DIPAHAMI)
    # ==========================================================================
    if submitted:
        payload = {
            "gender": gender_val,
            "age_bracket": age_bracket,
            "age_numeric": age_numeric,
            "number_inpatient": number_inpatient,
            "number_emergency": number_emergency,
            "number_outpatient": number_outpatient,
            "time_in_hospital": time_in_hospital,
            "diag_1": diag_1,
            "number_diagnoses": number_diagnoses,
            "num_lab_procedures": num_lab_procedures,
            "num_procedures": num_procedures,
            "num_medications": num_medications,
            "diabetes_med": diabetes_med,
            "insulin": insulin,
            "num_antidiabetic_meds": num_antidiabetic_meds,
            "num_med_changes": num_med_changes,
            "med_changed": med_changed,
            "a1c": a1c,
            "glu_serum": glu_serum,
        }

        X_patient = build_patient_feature_vector(payload)
        prob = float(model.predict_proba(X_patient)[0, 1])
        is_high = prob >= OPTIMAL_THRESHOLD

        st.markdown("---")
        left_res, right_res = st.columns([1.15, 1.25])

        with left_res:
            st.subheader("📌 Kesimpulan Skrining")

            # Visual Progress Meter Sederhana
            st.write(
                f"**Skor Risiko Pasien:** `{prob * 100:.1f}%` "
                f"(Batas Waspada RS: `{OPTIMAL_THRESHOLD * 100:.1f}%`)"
            )
            st.progress(min(max(prob, 0.0), 1.0))

            if is_high:
                st.markdown(
                    f"""
                    <div class="result-danger">
                        <h3>⚠️ PERLU PERHATIAN EKSTRA (RISIKO TINGGI)</h3>
                        <p>Pasien ini punya peluang cukup besar untuk <b>kembali masuk RS dalam 30 hari ke depan</b>.
                        Sebaiknya apoteker melakukan pendampingan obat intensif sebelum pasien pulang.</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="result-safe">
                        <h3>✅ KONDISI STABIL (RISIKO RENDAH)</h3>
                        <p>Risiko pasien kembali dirawat tergolong rendah. Pasien dapat dipulangkan
                        dengan edukasi obat rutin seperti biasa.</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.subheader("💊 Langkah yang Perlu Dilakukan Apoteker")
            if is_high:
                st.markdown(
                    '<div class="action-item"><b>1. Cek Ulang Semua Obat Pulang:</b> '
                    "Cocokkan obat lama dari rumah dengan resep baru agar tidak ada obat ganda atau terlewat.</div>",
                    unsafe_allow_html=True,
                )
                if insulin in ["Up", "Down"] or med_changed:
                    st.markdown(
                        '<div class="action-item"><b>2. Latih Cara Pakai Insulin / Dosis Baru:</b> '
                        "Pastikan pasien & keluarga paham dosis baru serta mengenali gejala <b>gula darah drop (hipoglikemia)</b> seperti gemetar dan keringat dingin.</div>",
                        unsafe_allow_html=True,
                    )
                if num_medications >= 5:
                    st.markdown(
                        f'<div class="action-item"><b>3. Buatkan Jadwal Minum Obat Harian:</b> '
                        f"Pasien membawa <b>{num_medications} jenis obat</b>. Tandai waktu minum obat (pagi/siang/malam) di etiket agar tidak bingung.</div>",
                        unsafe_allow_html=True,
                    )
                st.markdown(
                    '<div class="action-item"><b>4. Telepon Pemantauan Pasca-Pulang:</b> '
                    "Hubungi pasien atau keluarga pada <b>hari ke-3 dan ke-14</b> setelah pulang untuk memastikan obat diminum teratur.</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div class="action-item"><b>1. Jelaskan Aturan Pakai Obat:</b> '
                    "Pastikan pasien paham jam minum obat diabetes sebelum atau sesudah makan.</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    '<div class="action-item"><b>2. Ingatkan Jadwal Kontrol Poli:</b> '
                    "Pastikan pasien tahu kapan harus kembali kontrol dan membawa sisa obatnya.</div>",
                    unsafe_allow_html=True,
                )

        with right_res:
            st.subheader("🔎 Kenapa Hasilnya Seperti Ini?")
            st.caption(
                "Grafik di bawah menunjukkan kondisi pasien yang paling memengaruhi hasil prediksi:"
            )

            drivers = compute_simple_drivers(model, X_patient).head(7).iloc[::-1]
            fig, ax = plt.subplots(figsize=(6.8, 4.3))
            fig.patch.set_facecolor("#FFFFFF")
            ax.set_facecolor("#FFFFFF")

            bar_colors = ["#E05252" if val > 0 else "#189AB4" for val in drivers["Dampak"]]
            ax.barh(
                drivers["Penjelasan"],
                drivers["Dampak"],
                color=bar_colors,
                height=0.58,
                edgecolor="none",
            )
            ax.axvline(0, color="#64748B", linewidth=1, linestyle="--")
            ax.set_xlabel("← Menurunkan Risiko   |   Menaikkan Risiko →", fontsize=9.5, color="#334155")
            ax.tick_params(axis="y", labelsize=9.5, colors="#1E293B")
            ax.tick_params(axis="x", labelsize=8.5, colors="#64748B")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(axis="x", linestyle=":", alpha=0.45)
            plt.tight_layout()
            st.pyplot(fig)

            st.info(
                "💡 **Cara baca grafik:** Batang **merah ke kanan** berarti kondisi tersebut "
                "membuat pasien lebih rentan masuk RS lagi. Batang **biru ke kiri** membantu "
                "melindungi pasien."
            )

# ------------------------------------------------------------------------------
# TAB 2: CEK BANYAK PASIEN SEKALIGUS
# ------------------------------------------------------------------------------
with tab2:
    st.markdown('<div class="clean-card">', unsafe_allow_html=True)
    st.subheader("📋 Skrining Daftar Pasien Pulang Hari Ini")
    st.write(
        "Punya daftar banyak pasien yang akan pulang hari ini? Unggah file `.csv` pasien di sini, "
        "dan sistem akan otomatis mengurutkan pasien dari yang **paling butuh perhatian apoteker** hingga yang paling aman."
    )

    uploaded_csv = st.file_uploader("Pilih file CSV data pasien", type=["csv"])
    if uploaded_csv is not None:
        df_batch = pd.read_csv(uploaded_csv)
        missing_cols = [c for c in FEATURE_COLUMNS if c not in df_batch.columns]
        if missing_cols:
            for c in missing_cols:
                df_batch[c] = 0.0

        X_batch = df_batch[FEATURE_COLUMNS].copy()
        probs = model.predict_proba(X_batch)[:, 1]

        result_df = df_batch.copy()
        result_df.insert(0, "Skor_Risiko (%)", np.round(probs * 100, 1))
        result_df.insert(
            1,
            "Status_Tindakan",
            np.where(probs >= OPTIMAL_THRESHOLD, "⚠️ Perlu Pendampingan Ekstra", "✅ Edukasi Standar"),
        )
        result_df = result_df.sort_values("Skor_Risiko (%)", ascending=False)

        n_total = len(result_df)
        n_high = int((probs >= OPTIMAL_THRESHOLD).sum())
        m1, m2, m3 = st.columns(3)
        m1.metric("Total Pasien Dicek", f"{n_total:,} pasien")
        m2.metric("Butuh Pendampingan Ekstra", f"{n_high:,} pasien")
        m3.metric("Persentase Prioritas", f"{(n_high / max(n_total, 1)) * 100:.1f}%")

        st.dataframe(result_df.head(50), use_container_width=True)

        st.download_button(
            label="📥 Download Hasil Urutan Prioritas Pasien (CSV)",
            data=result_df.to_csv(index=False).encode("utf-8"),
            file_name="daftar_prioritas_pasien_pulang.csv",
            mime="text/csv",
        )
    st.markdown("</div>", unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# TAB 3: INFO MODEL DENGAN BAHASA SEDERHANA
# ------------------------------------------------------------------------------
with tab3:
    st.markdown('<div class="clean-card">', unsafe_allow_html=True)
    st.subheader("ℹ️ Bagaimana Sistem Ini Bekerja?")
    st.markdown(
        f"""
        1. **Belajar dari 69.970 Riwayat Pasien Diabetes:** Sistem ini dilatih menggunakan puluhan ribu data rawat inap pasien diabetes untuk mengenali pola pasien yang sering kembali masuk rumah sakit dalam waktu kurang dari 30 hari.
        2. **Fokus Mencegah Pasien Terlewat:** Ambang batas waspada disetel pada angka **{OPTIMAL_THRESHOLD * 100:.1f}%** agar sistem lebih sensitif menangkap pasien berisiko tinggi (mampu menjaring **60%** kasus berisiko tinggi, **1,43 kali lebih efektif** dibanding memilih pasien secara acak).
        3. **Bukan Pengganti Keputusan Klinis:** Hasil skor berfungsi sebagai alat bantu prioritas kerja apoteker klinis di bangsal rawat inap agar waktu edukasi terfokus pada pasien yang paling membutuhkan.
        """
    )
    st.markdown("</div>", unsafe_allow_html=True)
