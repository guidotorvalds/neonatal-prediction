import streamlit as st
import pandas as pd
import numpy as np
import joblib
import warnings
# Menghapus import shap dan matplotlib.pyplot

warnings.filterwarnings('ignore')

# --- Konfigurasi Halaman ---
st.set_page_config(
    page_title="Neonatal Mortality Prediction System",
    layout="wide"
)

# --- Path Files ---
# Sesuaikan path jika model dan scaler tidak berada langsung di folder 'models'
MODEL_PATH = "models/svm_neonatal_mortality_model.joblib"
SCALER_PATH = "models/standard_scaler.joblib"
# DATASET_PATH tidak lagi diperlukan karena SHAP telah dihapus.

# --- Definisi Fitur Kategorikal dan Urutan ---
COMPLICATION_OPTIONS = ['None', 'Sepsis', 'Asphyxia', 'Preeclampsia']
PLACE_OPTIONS = ['Hospital', 'Clinic'] 

# URUTAN FITUR YANG TELAH DIVERIFIKASI (Total 10 Kolom)
# URUTAN INI SANGAT PENTING DAN HARUS SAMA DENGAN SAAT MODEL DILATIH.
FEATURE_ORDER = [
    'Birth_Weight_kg', 
    'Gestational_Age_weeks', 
    'Maternal_Age_years', 
    'Antenatal_Visits', 
    'Breastfeeding_Initiation_hrs', 
    'Delivery_Complications_None', 
    'Delivery_Complications_Preeclampsia', 
    'Delivery_Complications_Sepsis', 
    'Place_of_Delivery_Home',       
    'Place_of_Delivery_Hospital'    
]

# --- Load Model dan Scaler (Caching) ---
@st.cache_resource
def load_assets():
    """Memuat model dan scaler yang telah disimpan."""
    try:
        # Load Model
        model = joblib.load(MODEL_PATH)
        # Load Scaler
        scaler = joblib.load(SCALER_PATH)

        # Mengembalikan model, scaler, dan urutan fitur yang pasti
        return model, scaler, FEATURE_ORDER
        
    except FileNotFoundError:
        st.error(f"Error: Model ({MODEL_PATH}) atau Scaler ({SCALER_PATH}) tidak ditemukan. Pastikan file joblib berada di folder 'models'.")
        return None, None, None

# Variabel global untuk model dan scaler
svm_model, scaler, feature_names = load_assets()


# --- Fungsi Preprocessing Data Input ---
def preprocess_input(input_df, feature_names):
    """
    Melakukan One-Hot Encoding (OHE) untuk input kategorikal
    dan Scaling untuk input numerik, sesuai urutan fitur model.
    """
    
    # 1. Inisialisasi semua kolom OHE yang diperlukan dengan nilai 0
    ohe_data = {
        'Delivery_Complications_None': 0,
        'Delivery_Complications_Preeclampsia': 0,
        'Delivery_Complications_Sepsis': 0,
        'Place_of_Delivery_Home': 0,       
        'Place_of_Delivery_Hospital': 0    
    }
    
    comp = input_df['Delivery_Complications'].iloc[0]
    place = input_df['Place_of_Delivery'].iloc[0]
    
    # Logika OHE
    
    # Untuk Komplikasi: Asumsikan 'Asphyxia' akan diserap ke dalam 'Preeclampsia' 
    # atau 'Sepsis' jika model hanya menggunakan 3 kolom OHE Komplikasi (None, Preeclampsia, Sepsis).
    # Berdasarkan FEATURE_ORDER, Asphyxia adalah kolom yang didrop (drop_first=True, 4 kategori -> 3 kolom OHE).
    # Namun, karena kita tidak tahu mana yang didrop, kita ikuti FEATURE_ORDER:
    # 'None', 'Preeclampsia', 'Sepsis'. Jika input adalah 'Asphyxia', maka semua OHE = 0.
    
    if comp == 'None':
        ohe_data['Delivery_Complications_None'] = 1
    elif comp == 'Preeclampsia':
        ohe_data['Delivery_Complications_Preeclampsia'] = 1
    elif comp == 'Sepsis':
        ohe_data['Delivery_Complications_Sepsis'] = 1
    # Jika comp == 'Asphyxia', maka semua OHE Delivery_Complications tetap 0, 
    # yang secara implisit merepresentasikan Asphyxia jika 'None' tidak di-set.
        
    # Untuk Tempat Persalinan: Hanya ada Hospital dan Clinic. Home diasumsikan didrop
    # atau diwakili oleh kolom Place_of_Delivery_Hospital = 0.
    # Berdasarkan FEATURE_ORDER, 'Home' dan 'Hospital' ada. 'Clinic' kemungkinan yang didrop.
    
    if place == 'Hospital':
        ohe_data['Place_of_Delivery_Hospital'] = 1
    elif place == 'Clinic':
        # Clinic adalah baseline/reference category (semua OHE Place = 0)
        pass 
    
    # 2. Gabungkan Fitur Numerik dan OHE
    final_data = {
        'Birth_Weight_kg': input_df['Birth_Weight_kg'].iloc[0],
        'Gestational_Age_weeks': input_df['Gestational_Age_weeks'].iloc[0],
        'Maternal_Age_years': input_df['Maternal_Age_years'].iloc[0],
        'Antenatal_Visits': input_df['Antenatal_Visits'].iloc[0],
        'Breastfeeding_Initiation_hrs': input_df['Breastfeeding_Initiation_hrs'].iloc[0]
    }
    
    # Tambahkan OHE data, HANYA yang ada di FEATURE_ORDER
    final_data.update({k: v for k, v in ohe_data.items() if k in feature_names})

    # Konversi ke DataFrame dan memastikan urutan kolom sesuai training
    processed_df = pd.DataFrame([final_data])[feature_names] 
    
    # 3. Scaling
    scaled_data = scaler.transform(processed_df)
    
    # Mengembalikan data yang sudah diskala (untuk prediksi) dan data 
    # yang diproses (nilai fitur aktual, tidak terpakai lagi tanpa SHAP)
    return scaled_data

# =========================================================================
# === START DASHBOARD PREDIKSI ===
# =========================================================================

st.title("🩺 Sistem Prediksi Mortalitas Neonatal")
st.markdown("Masukkan data klinis bayi dan ibu untuk memprediksi luaran neonatal (Alive/Died).")

# Pengecekan aset
if svm_model is None or scaler is None:
    st.stop()


# --- Area Input Pengguna ---
st.subheader("Data Klinis Pasien")
with st.form("prediction_form"):
    
    # Row 1: Klinis Utama
    col_r1_1, col_r1_2, col_r1_3 = st.columns(3)
    
    birth_weight = col_r1_1.number_input("Berat Lahir (kg)", min_value=0.5, max_value=5.0, value=2.5, step=0.1, key="bw")
    gestational_age = col_r1_2.number_input("Usia Kehamilan (minggu)", min_value=25, max_value=42, value=35, step=1, key="ga")
    maternal_age = col_r1_3.number_input("Usia Ibu (tahun)", min_value=15, max_value=50, value=28, step=1, key="ma")

    # Row 2: Perawatan & Komplikasi
    col_r2_1, col_r2_2 = st.columns(2)
    antenatal_visits = col_r2_1.number_input("Kunjungan Antenatal", min_value=0, max_value=15, value=4, step=1, key="av")
    delivery_complications = col_r2_2.selectbox("Komplikasi Persalinan", options=COMPLICATION_OPTIONS, key="comp")

    # Row 3: Detail Lain
    col_r3_1, col_r3_2 = st.columns(2)
    # Catatan: Asumsi 'Home' adalah kolom yang didrop/baseline jika Hospital=0
    place_of_delivery = col_r3_1.selectbox("Tempat Persalinan", options=PLACE_OPTIONS, key="place") 
    breastfeeding_initiation = col_r3_2.number_input("Inisiasi Menyusui (jam)", min_value=0, max_value=24, value=12, step=1, key="bi")
    
    
    # Submit Button
    submit_button = st.form_submit_button("Lakukan Prediksi")

# --- Area Output Prediksi ---
if submit_button:
    
    # 1. Kumpulkan Input
    input_data = pd.DataFrame({
        'Birth_Weight_kg': [birth_weight],
        'Gestational_Age_weeks': [gestational_age],
        'Maternal_Age_years': [maternal_age],
        'Antenatal_Visits': [antenatal_visits],
        'Delivery_Complications': [delivery_complications],
        'Place_of_Delivery': [place_of_delivery],
        'Breastfeeding_Initiation_hrs': [breastfeeding_initiation]
    })
    
    # 2. Preprocessing & Scaling
    try:
        # Panggil fungsi preprocessing, kini hanya mengembalikan scaled_input
        scaled_input = preprocess_input(input_data, feature_names)
    except Exception as e:
        st.error(f"Kesalahan Fatal dalam Preprocessing Data: {e}")
        st.warning("Periksa konfigurasi input dan urutan fitur di `FEATURE_ORDER`.")
        st.stop()
        
    # 3. Prediksi
    prediction = svm_model.predict(scaled_input)[0]
    prediction_proba = svm_model.predict_proba(scaled_input)[0]
    
    st.markdown("---")
    st.subheader("🔬 Hasil Prediksi Model")
    
    col_out_1, col_out_2 = st.columns([1, 2])

    if prediction == 1:
        # Hasil Prediksi: Died
        risk_proba = prediction_proba[1]
        col_out_1.error("PREDIKSI: DIED (Risiko Tinggi)")
        col_out_2.metric("Probabilitas Risiko Kematian", f"{risk_proba*100:.2f}%", delta=f"{prediction_proba[0]*100:.2f}% Probabilitas Alive", delta_color="inverse")
        st.markdown(f"**Tingkat Kepastian Model (Kelas 'Died'):** `{risk_proba*100:.2f}%`")
        
        st.warning("Bayi diprediksi memiliki risiko tinggi mortalitas neonatal. Intervensi medis segera mungkin diperlukan.")
        
    else:
        # Hasil Prediksi: Alive
        risk_proba = prediction_proba[0]
        col_out_1.success("PREDIKSI: ALIVE (Risiko Rendah)")
        col_out_2.metric("Probabilitas Bertahan Hidup", f"{risk_proba*100:.2f}%", delta=f"{prediction_proba[1]*100:.2f}% Probabilitas Died")
        st.markdown(f"**Tingkat Kepastian Model (Kelas 'Alive'):** `{risk_proba*100:.2f}%`")
        
        st.info("Bayi diprediksi memiliki peluang tinggi untuk bertahan hidup. Lanjutkan pemantauan standar.")

    st.markdown("---")
    st.caption("Catatan: Prediksi ini bersifat probabilistik. Selalu konsultasikan dengan tenaga medis profesional.")