# app_analytics.py (FINAL FIX: Organisasi Tata Letak Dashboard)

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc, roc_auc_score, accuracy_score
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
import warnings
import io

warnings.filterwarnings('ignore')
sns.set_style('whitegrid')
RANDOM_STATE = 42

# --- Konfigurasi Halaman ---
st.set_page_config(
    page_title="Neonatal Mortality Analytics Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Path Files ---
DATA_PATH = "data/neonatal_mortality_dataset.csv" 
MODEL_PATH = "models/svm_neonatal_mortality_model.joblib"
SCALER_PATH = "models/standard_scaler.joblib"

# URUTAN FITUR HARUS SAMA DENGAN SAAT MODEL DILATIH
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

# --- Fungsi Load Aset (Model & Scaler) ---
@st.cache_resource
def load_assets():
    try:
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        return model, scaler
    except FileNotFoundError:
        st.error("Error: Model atau Scaler tidak ditemukan. Pastikan file joblib berada di folder 'models'.")
        return None, None

# --- Fungsi Load Data & Preprocessing untuk Analisis (EDA) ---
@st.cache_data
def load_data_for_analysis():
    try:
        data = pd.read_csv(DATA_PATH)
        data['Delivery_Complications'] = data['Delivery_Complications'].fillna('None') 
        
        alive_count = data['Neonatal_Outcome'].value_counts().get('Alive', 0)
        died_count = data['Neonatal_Outcome'].value_counts().get('Died', 0)
        total = alive_count + died_count
        mortality_rate = (died_count / total) * 100 if total > 0 else 0
        return data, mortality_rate
    except FileNotFoundError:
        st.error(f"File dataset tidak ditemukan di: {DATA_PATH}. Pastikan file berada di folder 'data'.")
        return pd.DataFrame(), 0

# --- Fungsi Load Data & Preprocessing untuk Evaluasi Model (Split Ratio 0.2) ---
@st.cache_data
def load_data_for_evaluation(_scaler_obj): 
    try:
        df = pd.read_csv(DATA_PATH)
        df['Delivery_Complications'] = df['Delivery_Complications'].fillna('None') 
        
        # 1. Encoding
        X_raw = df.drop('Neonatal_Outcome', axis=1)
        y = df['Neonatal_Outcome'].map({'Alive': 0, 'Died': 1})
        
        # Lakukan OHE dengan drop_first=True (Sesuai notebook)
        X_encoded = pd.get_dummies(X_raw, columns=['Delivery_Complications', 'Place_of_Delivery'], drop_first=True)
        
        # Buat daftar kolom yang diperlukan
        X_final = pd.DataFrame(index=X_encoded.index)
        for col in FEATURE_ORDER:
            if col in X_encoded.columns:
                X_final[col] = X_encoded[col]
            else:
                X_final[col] = 0
                
        X_final = X_final[FEATURE_ORDER]
        
        # 2. Split Data (FIXED: test_size=0.2, sesuai neonatal_svm.ipynb)
        X_train, X_test, y_train, y_test = train_test_split(
            X_final, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
        )
        
        # 3. Scaling (Hanya X_test yang perlu diskala untuk prediksi)
        X_test_scaled = _scaler_obj.transform(X_test) 

        return X_train, X_test_scaled, X_test, y_train, y_test
        
    except Exception as e:
        st.error(f"Error saat menyiapkan data evaluasi: {e}")
        return None, None, None, None, None

# =========================================================================
# === PLOT UTILITIES === 
# =========================================================================

# Fungsi untuk membuat ROC Curve
def plot_roc_curve(model, X_test_scaled, y_test):
    y_proba = model.predict_proba(X_test_scaled)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)
    
    fig, ax = plt.subplots(figsize=(4, 3.5)) # Ukuran disesuaikan
    ax.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate (Recall)')
    ax.set_title('ROC Curve')
    ax.legend(loc="lower right")
    return fig, roc_auc

# Fungsi untuk membuat Learning Curve
def plot_learning_curve(model, X_train, y_train):
    X_train_scaled = scaler.transform(X_train) 
    
    train_sizes, train_scores, test_scores = learning_curve(
        model, 
        X_train_scaled, 
        y_train, 
        cv=5, 
        n_jobs=-1, 
        train_sizes=np.linspace(.1, 1.0, 5), 
        scoring='accuracy'
    )
    
    train_scores_mean = np.mean(train_scores, axis=1)
    test_scores_mean = np.mean(test_scores, axis=1)
    
    fig, ax = plt.subplots(figsize=(4, 3.5)) # Ukuran disesuaikan
    ax.plot(train_sizes, train_scores_mean, 'o-', color="r", label="Training score")
    ax.plot(train_sizes, test_scores_mean, 'o-', color="g", label="Cross-validation score")
    ax.set_title("Learning Curve")
    ax.set_xlabel("Training Examples")
    ax.set_ylabel("Accuracy Score")
    ax.legend(loc="best")
    
    last_train_score = train_scores_mean[-1]
    last_test_score = test_scores_mean[-1]
    fitting_gap = (last_train_score - last_test_score) * 100
    
    return fig, fitting_gap

# Fungsi untuk membuat Feature Importance (Permutation Importance)
def plot_feature_importance(model, X_test_scaled, y_test, feature_names):
    r = permutation_importance(model, X_test_scaled, y_test, n_repeats=30, random_state=RANDOM_STATE, n_jobs=-1)
    
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance_Mean': r.importances_mean,
        'Importance_Std': r.importances_std
    }).sort_values(by='Importance_Mean', ascending=False).head(10)
    
    importance_df['Feature'] = importance_df['Feature'].str.replace('Delivery_Complications_', 'Komplikasi: ').str.replace('Place_of_Delivery_', 'Tempat: ').str.replace('_', ' ')
    
    fig, ax = plt.subplots(figsize=(4.5, 3.5)) # Ukuran disesuaikan
    sns.barplot(x='Importance_Mean', y='Feature', data=importance_df, ax=ax, color='skyblue')
    ax.set_title('Feature Importance')
    ax.set_xlabel('Mean Decrease in Accuracy')
    ax.set_ylabel('')
    
    return fig, importance_df

# =========================================================================
# === START DASHBOARD CONTENT ===
# =========================================================================

# Muat Aset Utama
svm_model, scaler = load_assets()
data_eda, mortality_rate = load_data_for_analysis()

if svm_model is None or scaler is None or data_eda.empty:
    st.stop()


st.title("👶 Neonatal Mortality: Analytics & Model Evaluation")

# Pemisahan Konten dengan Tab
tab_data, tab_model = st.tabs(["📊 Analisis Data & Kasus", "📈 Evaluasi & Performa Model"])

# =========================================================================
# === TAB 1: ANALISIS DATA & KASUS (EDA) ===
# =========================================================================

with tab_data:
    st.header("1. Ringkasan Dataset")
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Jumlah Sampel", f"{data_eda.shape[0]}", delta="Total Kasus")
    col2.metric("Jumlah Fitur", f"{data_eda.shape[1] - 1}")
    col3.metric("Tingkat Mortalitas", f"{mortality_rate:.2f}%", 
                delta=f"{data_eda['Neonatal_Outcome'].value_counts().get('Died', 0)} Kasus")
    
    st.subheader("Distribusi Variabel Target")
    # >> PERBAIKAN 1: Masukkan plot target ke dalam kolom untuk membatasi lebar.
    col_target_dist, _ = st.columns([1, 2]) # Gunakan 1/3 lebar layar
    with col_target_dist:
        fig, ax = plt.subplots(figsize=(3.5, 3))
        sns.countplot(x='Neonatal_Outcome', data=data_eda, ax=ax, palette='coolwarm')
        ax.set_title('Distribusi Outcome Neonatal')
        ax.set_xlabel('Outcome Neonatal')
        st.pyplot(fig)


    st.header("2. Analisis Fitur Klinis Kunci")

    feature_cols = ['Birth_Weight_kg', 'Gestational_Age_weeks', 'Maternal_Age_years']
    chart_cols = st.columns(3)

    for i, feature in enumerate(feature_cols):
        with chart_cols[i]:
            st.markdown(f"**Distribusi {feature.replace('_', ' ')}**")
            fig, ax = plt.subplots(figsize=(3.5, 3)) 
            sns.histplot(data=data_eda, x=feature, hue='Neonatal_Outcome', kde=True, ax=ax, palette={'Alive':'green', 'Died':'red'})
            plt.legend(title='Outcome', labels=['Alive', 'Died'])
            ax.set_title(f'Distribusi {feature}')
            st.pyplot(fig) # Plot ini sudah di dalam kolom 3-way, ukurannya bagus.
    
    st.subheader("Komplikasi Persalinan vs Outocme")
    # >> PERBAIKAN 2: Masukkan plot komplikasi ke dalam kolom untuk membatasi lebar.
    col_comp_plot, _ = st.columns([2, 1]) # Gunakan 2/3 lebar layar
    with col_comp_plot:
        fig, ax = plt.subplots(figsize=(5, 3.5)) 
        sns.countplot(data=data_eda, x='Delivery_Complications', hue='Neonatal_Outcome', ax=ax, palette={'Alive':'green', 'Died':'red'})
        ax.set_title('Hubungan Komplikasi dengan Outcome')
        ax.set_xlabel('Komplikasi Persalinan')
        plt.xticks(rotation=15, ha='right')
        st.pyplot(fig)

# =========================================================================
# === TAB 2: EVALUASI & PERFORMA MODEL === (Layout Revised)
# =========================================================================

with tab_model:
    st.header("3. Hasil Evaluasi Model SVM (Test Split 20%)")
    
    X_train, X_test_scaled, X_test_unscaled, y_train, y_test = load_data_for_evaluation(scaler)
    
    if X_test_scaled is None:
        st.stop()
        
    # Prediksi & Metrik
    y_pred = svm_model.predict(X_test_scaled)
    y_proba = svm_model.predict_proba(X_test_scaled)[:, 1] 
    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    report = classification_report(y_test, y_pred, target_names=['Alive (0)', 'Died (1)'], output_dict=True)
    roc_auc_val = roc_auc_score(y_test, y_proba)
    
    # Metrik Overview
    col_metric_1, col_metric_2, col_metric_3 = st.columns(3)
    col_metric_1.metric("Accuracy", f"{accuracy*100:.2f}%")
    col_metric_2.metric("AUC-ROC", f"{roc_auc_val:.2f}")
    col_metric_3.metric("Recall (Sensitivity) Kelas 'Died'", f"{report['Died (1)']['recall']*100:.2f}%")

    st.markdown("---")


    # =====================================================================
    # 3.1. Evaluasi Kinerja Klasik (CM dan Report side-by-side)
    st.subheader("3.1. Evaluasi Kinerja Klasik")
    col_cm, col_report = st.columns([5, 5]) 

    with col_cm:
        st.markdown("**Confusion Matrix**")
        fig_cm, ax_cm = plt.subplots(figsize=(4, 3.5)) 
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Alive (0)', 'Died (1)'], yticklabels=['Alive (0)', 'Died (1)'])
        ax_cm.set_title('Confusion Matrix')
        ax_cm.set_xlabel('Predicted')
        ax_cm.set_ylabel('True')
        st.pyplot(fig_cm)
        st.caption(f"False Negatives (Kasus Kematian Terlewat): **{cm[1, 0]}**")
    
    with col_report:
        st.markdown("**Classification Report**")
        report_str = f"""
| Class      | Precision | Recall | F1-Score | Support |
| :--------- | :-------- | :----- | :------- | :------ |
| Alive (0)  | {report['Alive (0)']['precision']:.2f}    | {report['Alive (0)']['recall']:.2f}  | {report['Alive (0)']['f1-score']:.2f} | {report['Alive (0)']['support']}   |
| **Died (1)** | **{report['Died (1)']['precision']:.2f}** | **{report['Died (1)']['recall']:.2f}** | **{report['Died (1)']['f1-score']:.2f}** | **{report['Died (1)']['support']}** |
"""
        st.markdown(report_str)
        st.caption("Fokus pada **Recall Kelas Died** untuk meminimalkan kegagalan deteksi.")
    
    st.markdown("---")

    # =====================================================================
    # 3.2. Stabilitas dan Diskriminasi Model (ROC dan Learning Curve side-by-side)
    st.subheader("3.2. Stabilitas dan Diskriminasi Model")
    col_roc, col_lc = st.columns([5, 5])

    with col_roc:
        st.markdown("**ROC Curve**")
        fig_roc, roc_auc_val = plot_roc_curve(svm_model, X_test_scaled, y_test)
        st.pyplot(fig_roc)
        st.info(f"AUC = **{roc_auc_val:.2f}**")

    with col_lc:
        st.markdown("**Learning Curve**")
        fig_lc, fitting_gap = plot_learning_curve(svm_model, X_train, y_train)
        st.pyplot(fig_lc)
        
        if fitting_gap > 5.0:
            st.warning(f"Gap: **{fitting_gap:.2f}%** (Potensi Overfitting)")
        else:
            st.success(f"Gap: **{fitting_gap:.2f}%** (Risiko Overfitting Minimal)")
        
    st.markdown("---")

    # =====================================================================
    # 3.3. Feature Importance
    st.subheader("3.3. Feature Importance")
    fig_fi, importance_df = plot_feature_importance(svm_model, X_test_scaled, y_test, FEATURE_ORDER)
    
    col_fi_plot, col_fi_table = st.columns([6, 4])
    
    with col_fi_plot:
        st.pyplot(fig_fi)
    
    with col_fi_table:
        st.markdown("**5 Fitur Paling Berpengaruh**")
        st.dataframe(importance_df[['Feature', 'Importance_Mean']].head(5).rename(columns={'Importance_Mean': 'Penurunan Akurasi Rata-rata'}), 
                     use_container_width=True)