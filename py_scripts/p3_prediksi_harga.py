import matplotlib
matplotlib.use('Agg')

import os
os.chdir(r'C:\Users\MyPC PRO\Documents\ml_tutorial')
os.makedirs('output', exist_ok=True)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 12

print('Semua library berhasil di-import!')

# -------------------------------------------------------------------
# 2. Muat Dataset
# -------------------------------------------------------------------
DATA_DIR = 'datasets/daftar-harga-rumah-jabodetabek'

df = pd.read_csv(os.path.join(DATA_DIR, 'jabodetabek_house_price.csv'))

print(f'\nDataset dimuat: {df.shape[0]} baris, {df.shape[1]} kolom')
print(f'\nKolom: {df.columns.tolist()}')

print(df.head(10))

# -------------------------------------------------------------------
# 3. Exploratory Data Analysis (EDA)
# -------------------------------------------------------------------

# Info dataset
print('=== INFO DATASET ===')
print(df.info())
print()
print('=== STATISTIK DESKRIPTIF ===')
print(df.describe())

# Identifikasi kolom harga (target) dan fitur
print('=== KOLOM DATASET ===')
for col in df.columns:
    if df[col].dtype == 'object':
        print(f'  {col} (teks) - {df[col].nunique()} unique values - contoh: {df[col].dropna().iloc[:3].tolist()}')
    else:
        print(f'  {col} (angka) - range: {df[col].min()} - {df[col].max()}')

# Cari kolom harga secara otomatis
harga_col = None
for col in df.columns:
    col_lower = col.lower()
    if any(keyword in col_lower for keyword in ['harga', 'price', 'nilai']):
        harga_col = col
        break

# Fallback: kolom numerik dengan nilai terbesar
if harga_col is None:
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    max_means = {col: df[col].mean() for col in numeric_cols}
    harga_col = max(max_means, key=max_means.get)

print(f'Kolom harga terdeteksi: {harga_col}')
print(f'Range harga: Rp {df[harga_col].min():,.0f} - Rp {df[harga_col].max():,.0f}')
print(f'Rata-rata  : Rp {df[harga_col].mean():,.0f}')

# Missing values
print('=== MISSING VALUES ===')
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(1)
missing_df = pd.DataFrame({'Missing': missing, 'Persen (%)': missing_pct})
print(missing_df[missing_df['Missing'] > 0])
print(f'\nTotal missing: {missing.sum()} dari {len(df) * len(df.columns)} cells')

# Distribusi harga rumah
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Histogram harga
axes[0].hist(df[harga_col].dropna(), bins=50, color='steelblue',
             edgecolor='white', alpha=0.8)
axes[0].set_title('Distribusi Harga Rumah Jabodetabek', fontweight='bold')
axes[0].set_xlabel(f'{harga_col}')
axes[0].set_ylabel('Jumlah')
axes[0].axvline(df[harga_col].median(), color='red', linestyle='--',
                label=f'Median: Rp {df[harga_col].median():,.0f}')
axes[0].legend()

# Log-transformed (lebih mudah dibaca)
harga_log = np.log1p(df[harga_col].dropna())
axes[1].hist(harga_log, bins=50, color='#2ecc71', edgecolor='white', alpha=0.8)
axes[1].set_title('Distribusi Harga (Log Scale)', fontweight='bold')
axes[1].set_xlabel(f'Log({harga_col})')
axes[1].set_ylabel('Jumlah')

plt.tight_layout()
plt.savefig('output/p3_fig1.png', dpi=100, bbox_inches='tight'); plt.close()

print('Harga rumah sangat "skewed" (miring ke kanan) - sedikit rumah yang sangat mahal.')

# Cari kolom lokasi/kota
lokasi_col = None
for col in df.columns:
    col_lower = col.lower()
    if any(kw in col_lower for kw in ['kota', 'city', 'lokasi', 'location', 'area', 'kabupaten']):
        lokasi_col = col
        break

if lokasi_col is None:
    # Fallback: kolom teks dengan 3-20 unique values
    for col in df.select_dtypes(include='object').columns:
        if 3 <= df[col].nunique() <= 20:
            lokasi_col = col
            break

if lokasi_col:
    print(f'Kolom lokasi: {lokasi_col}')

    # Harga rata-rata per lokasi
    harga_per_lokasi = df.groupby(lokasi_col)[harga_col].median().sort_values(ascending=True)

    plt.figure(figsize=(12, max(6, len(harga_per_lokasi) * 0.4)))
    colors = sns.color_palette('viridis', len(harga_per_lokasi))
    plt.barh(harga_per_lokasi.index, harga_per_lokasi.values, color=colors)
    plt.title('Median Harga Rumah per Lokasi', fontweight='bold', fontsize=14)
    plt.xlabel(f'Median {harga_col}')
    plt.tight_layout()
    plt.savefig('output/p3_fig2.png', dpi=100, bbox_inches='tight'); plt.close()
else:
    print('Kolom lokasi tidak ditemukan')

# Correlation heatmap - fitur mana yang paling berkorelasi dengan harga?
numeric_df = df.select_dtypes(include=[np.number])

plt.figure(figsize=(10, 8))
corr_matrix = numeric_df.corr()
sns.heatmap(corr_matrix, annot=True, cmap='RdBu_r', center=0,
            fmt='.2f', linewidths=1, linecolor='white')
plt.title('Correlation Matrix: Hubungan Antar Fitur', fontweight='bold', fontsize=14)
plt.tight_layout()
plt.savefig('output/p3_fig3.png', dpi=100, bbox_inches='tight'); plt.close()

# Top korelasi dengan harga
if harga_col in corr_matrix.columns:
    korelasi_harga = corr_matrix[harga_col].drop(harga_col).abs().sort_values(ascending=False)
    print('\n=== KORELASI DENGAN HARGA (tertinggi ke terendah) ===')
    for fitur, corr in korelasi_harga.items():
        bar = '#' * int(corr * 20)
        print(f'  {fitur:25s} : {corr:.3f} {bar}')

# -------------------------------------------------------------------
# 4. Data Preprocessing
# -------------------------------------------------------------------

# Buat salinan data untuk preprocessing
df_clean = df.copy()

# 1. Hapus baris yang harganya kosong (kita butuh ini sebagai target)
df_clean = df_clean.dropna(subset=[harga_col])
print(f'Setelah hapus harga kosong: {len(df_clean)} baris')

# 2. Hapus outlier ekstrem (harga terlalu tinggi/rendah yang tidak masuk akal)
Q1 = df_clean[harga_col].quantile(0.05)
Q3 = df_clean[harga_col].quantile(0.95)
df_clean = df_clean[(df_clean[harga_col] >= Q1) & (df_clean[harga_col] <= Q3)]
print(f'Setelah hapus outlier: {len(df_clean)} baris')
print(f'Range harga: Rp {df_clean[harga_col].min():,.0f} - Rp {df_clean[harga_col].max():,.0f}')

# 3. Isi missing values
# Numerik: isi dengan median
for col in df_clean.select_dtypes(include=[np.number]).columns:
    df_clean[col] = df_clean[col].fillna(df_clean[col].median())

# Kategorikal: isi dengan modus
for col in df_clean.select_dtypes(include='object').columns:
    df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0])

print(f'Missing values tersisa: {df_clean.isnull().sum().sum()}')

# 4. Encoding kolom kategorikal (ubah teks menjadi angka)
# Komputer tidak bisa memproses teks - harus diubah ke angka

label_encoders = {}  # Simpan encoder untuk nanti dipakai prediksi

for col in df_clean.select_dtypes(include='object').columns:
    le = LabelEncoder()
    df_clean[col] = le.fit_transform(df_clean[col].astype(str))
    label_encoders[col] = le
    print(f'  Encoded "{col}": {len(le.classes_)} kategori -> angka 0-{len(le.classes_)-1}')

print(f'\nSemua kolom sekarang berupa angka!')
print(df_clean.head())

# 5. Pisahkan fitur (X) dan target (y)
# X = semua kolom kecuali harga
# y = harga (yang mau kita prediksi)

y = df_clean[harga_col]                    # Target: harga rumah
X = df_clean.drop(columns=[harga_col])     # Fitur: semua kolom lainnya

# Hapus kolom yang tidak relevan (jika ada)
cols_to_drop = [col for col in X.columns if any(kw in col.lower()
                for kw in ['unnamed', 'index', 'id', 'url', 'link', 'title', 'judul'])]
if cols_to_drop:
    X = X.drop(columns=cols_to_drop)
    print(f'Kolom dihapus (tidak relevan): {cols_to_drop}')

print(f'\nFitur (X): {X.shape[1]} kolom')
print(f'  Kolom: {X.columns.tolist()}')
print(f'Target (y): {harga_col}')
print(f'Data: {len(X)} baris')

# 6. Split train/test (80% belajar, 20% ujian)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f'\nTraining set : {len(X_train)} baris (80%)')
print(f'Testing set  : {len(X_test)} baris (20%)')

# -------------------------------------------------------------------
# 5. Model 1: Linear Regression
# -------------------------------------------------------------------

# Buat dan latih model
model_lr = LinearRegression()
model_lr.fit(X_train, y_train)              # Latih model dengan training data

# Prediksi harga untuk testing data
y_pred_lr = model_lr.predict(X_test)

# Evaluasi
r2_lr = r2_score(y_test, y_pred_lr)
mae_lr = mean_absolute_error(y_test, y_pred_lr)
rmse_lr = np.sqrt(mean_squared_error(y_test, y_pred_lr))

print('=' * 50)
print('HASIL MODEL: LINEAR REGRESSION')
print('=' * 50)
print(f'R-squared (R2)     : {r2_lr:.4f}  ({r2_lr*100:.1f}% variance explained)')
print(f'MAE                : Rp {mae_lr:,.0f}')
print(f'RMSE               : Rp {rmse_lr:,.0f}')
print()
print(f'Artinya: prediksi model meleset rata-rata Rp {mae_lr:,.0f} dari harga sebenarnya')

if r2_lr > 0.7:
    print(f'\nR2 = {r2_lr:.2f} -> Model BAIK! Bisa menjelaskan {r2_lr*100:.0f}% variasi harga.')
elif r2_lr > 0.5:
    print(f'\nR2 = {r2_lr:.2f} -> Model CUKUP. Masih bisa ditingkatkan.')
else:
    print(f'\nR2 = {r2_lr:.2f} -> Model LEMAH. Perlu model yang lebih kompleks.')

# Visualisasi: Actual vs Predicted
plt.figure(figsize=(10, 8))
plt.scatter(y_test, y_pred_lr, alpha=0.4, color='steelblue', s=30)

# Garis diagonal (prediksi sempurna)
min_val = min(y_test.min(), y_pred_lr.min())
max_val = max(y_test.max(), y_pred_lr.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2,
         label='Prediksi Sempurna')

plt.title(f'Linear Regression: Harga Aktual vs Prediksi (R2={r2_lr:.3f})',
          fontweight='bold', fontsize=14)
plt.xlabel('Harga Aktual (Rp)', fontsize=12)
plt.ylabel('Harga Prediksi (Rp)', fontsize=12)
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('output/p3_fig4.png', dpi=100, bbox_inches='tight'); plt.close()

print('Semakin dekat titik ke garis merah = semakin akurat prediksi!')

# -------------------------------------------------------------------
# 6. Model 2: Random Forest Regressor
# -------------------------------------------------------------------

model_rf = RandomForestRegressor(
    n_estimators=100,    # 100 "pohon keputusan"
    max_depth=15,        # Kedalaman maksimum tiap pohon
    random_state=42,
    n_jobs=-1            # Gunakan semua CPU core
)
model_rf.fit(X_train, y_train)

# Prediksi
y_pred_rf = model_rf.predict(X_test)

# Evaluasi
r2_rf = r2_score(y_test, y_pred_rf)
mae_rf = mean_absolute_error(y_test, y_pred_rf)
rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))

print('=' * 50)
print('HASIL MODEL: RANDOM FOREST')
print('=' * 50)
print(f'R-squared (R2)     : {r2_rf:.4f}  ({r2_rf*100:.1f}% variance explained)')
print(f'MAE                : Rp {mae_rf:,.0f}')
print(f'RMSE               : Rp {rmse_rf:,.0f}')
print()
print(f'Artinya: prediksi model meleset rata-rata Rp {mae_rf:,.0f} dari harga sebenarnya')

# Visualisasi: Actual vs Predicted - Random Forest
plt.figure(figsize=(10, 8))
plt.scatter(y_test, y_pred_rf, alpha=0.4, color='#2ecc71', s=30)

min_val = min(y_test.min(), y_pred_rf.min())
max_val = max(y_test.max(), y_pred_rf.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2,
         label='Prediksi Sempurna')

plt.title(f'Random Forest: Harga Aktual vs Prediksi (R2={r2_rf:.3f})',
          fontweight='bold', fontsize=14)
plt.xlabel('Harga Aktual (Rp)', fontsize=12)
plt.ylabel('Harga Prediksi (Rp)', fontsize=12)
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('output/p3_fig5.png', dpi=100, bbox_inches='tight'); plt.close()

# -------------------------------------------------------------------
# Perbandingan Model
# -------------------------------------------------------------------

comparison = pd.DataFrame({
    'Model': ['Linear Regression', 'Random Forest'],
    'R-squared': [r2_lr, r2_rf],
    'MAE (Rp)': [mae_lr, mae_rf],
    'RMSE (Rp)': [rmse_lr, rmse_rf]
})

print('=== PERBANDINGAN MODEL ===')
print(comparison.to_string(index=False))

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
metrics = ['R-squared', 'MAE (Rp)', 'RMSE (Rp)']
colors = [['#3498db', '#2ecc71'], ['#3498db', '#2ecc71'], ['#3498db', '#2ecc71']]

for i, metric in enumerate(metrics):
    values = comparison[metric].values
    bars = axes[i].bar(['Linear Reg', 'Random Forest'], values,
                       color=['#3498db', '#2ecc71'], edgecolor='white', linewidth=2)
    axes[i].set_title(metric, fontweight='bold', fontsize=13)
    for bar in bars:
        height = bar.get_height()
        if 'Rp' in metric:
            axes[i].text(bar.get_x() + bar.get_width()/2., height,
                         f'Rp {height:,.0f}', ha='center', va='bottom', fontweight='bold', fontsize=9)
        else:
            axes[i].text(bar.get_x() + bar.get_width()/2., height,
                         f'{height:.4f}', ha='center', va='bottom', fontweight='bold')

plt.suptitle('Perbandingan: Linear Regression vs Random Forest',
             fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('output/p3_fig6.png', dpi=100, bbox_inches='tight'); plt.close()

winner = 'Random Forest' if r2_rf > r2_lr else 'Linear Regression'
print(f'\nPemenang: {winner}!')

# -------------------------------------------------------------------
# 7. Feature Importance
# -------------------------------------------------------------------

# Feature importance dari Random Forest
importance = pd.DataFrame({
    'Fitur': X.columns,
    'Importance': model_rf.feature_importances_
}).sort_values('Importance', ascending=True)

plt.figure(figsize=(10, max(6, len(importance) * 0.4)))
colors_imp = sns.color_palette('viridis', len(importance))
plt.barh(importance['Fitur'], importance['Importance'], color=colors_imp)
plt.title('Feature Importance: Faktor yang Paling Mempengaruhi Harga Rumah',
          fontweight='bold', fontsize=14)
plt.xlabel('Importance Score')
plt.tight_layout()
plt.savefig('output/p3_fig7.png', dpi=100, bbox_inches='tight'); plt.close()

print('\n=== TOP 5 FAKTOR PENENTU HARGA RUMAH ===')
top5 = importance.tail(5).iloc[::-1]
for i, (_, row) in enumerate(top5.iterrows(), 1):
    print(f'  {i}. {row["Fitur"]} ({row["Importance"]:.3f})')

# -------------------------------------------------------------------
# 8. Fitur Interaktif: Cek Harga Rumahmu!
# -------------------------------------------------------------------

# Gunakan model terbaik (Random Forest)
best_model = model_rf

print('=== CEK HARGA RUMAH ===')
print(f'Fitur yang dibutuhkan: {X.columns.tolist()}')
print()

# Statistik untuk referensi
print('=== REFERENSI NILAI ===')
for col in X.columns:
    print(f'  {col}: min={X[col].min():.0f}, median={X[col].median():.0f}, max={X[col].max():.0f}')

# -------------------------------------------------------------------
# Prediksi Contoh Rumah
# -------------------------------------------------------------------

def prediksi_harga_rumah(fitur_dict):
    """Prediksi harga rumah berdasarkan fitur yang diberikan."""
    # Buat DataFrame dengan kolom yang sama seperti training data
    input_data = pd.DataFrame([fitur_dict])

    # Pastikan kolom sesuai urutan training
    for col in X.columns:
        if col not in input_data.columns:
            input_data[col] = X[col].median()  # Default: median

    input_data = input_data[X.columns]
    harga_prediksi = best_model.predict(input_data)[0]

    return harga_prediksi


# --- Contoh prediksi ---
# Gunakan nilai median sebagai baseline
contoh_rumah = {col: X[col].median() for col in X.columns}

harga = prediksi_harga_rumah(contoh_rumah)
print(f'Rumah dengan spesifikasi median:')
for k, v in contoh_rumah.items():
    print(f'  {k} = {v:.0f}')
print(f'\n  Estimasi Harga: Rp {harga:,.0f}')

# Contoh rumah besar
rumah_besar = contoh_rumah.copy()
# Gandakan fitur yang berkaitan dengan ukuran
for col in rumah_besar:
    col_lower = col.lower()
    if any(kw in col_lower for kw in ['luas', 'area', 'bangunan', 'tanah', 'building', 'land', 'lb', 'lt']):
        rumah_besar[col] = X[col].quantile(0.9)

harga_besar = prediksi_harga_rumah(rumah_besar)
print(f'\nRumah besar (luas top 10%):')
print(f'  Estimasi Harga: Rp {harga_besar:,.0f}')
print(f'  Selisih: Rp {harga_besar - harga:,.0f} lebih mahal ({((harga_besar/harga)-1)*100:.0f}%)')

# -------------------------------------------------------------------
# Simulasi: Bagaimana Luas Bangunan Mempengaruhi Harga?
# -------------------------------------------------------------------

# Cari kolom luas bangunan
luas_col = None
for col in X.columns:
    if any(kw in col.lower() for kw in ['luas', 'bangunan', 'building', 'lb']):
        luas_col = col
        break

if luas_col is None:
    luas_col = X.columns[0]  # Fallback

# Simulasi: variasikan luas, fitur lain tetap median
luas_range = np.linspace(X[luas_col].quantile(0.1), X[luas_col].quantile(0.9), 20)
harga_simulasi = []

for luas in luas_range:
    fitur = {col: X[col].median() for col in X.columns}
    fitur[luas_col] = luas
    harga_simulasi.append(prediksi_harga_rumah(fitur))

plt.figure(figsize=(10, 6))
plt.plot(luas_range, harga_simulasi, 'b-o', linewidth=2, markersize=6)
plt.fill_between(luas_range, harga_simulasi, alpha=0.1, color='blue')
plt.title(f'Simulasi: Pengaruh {luas_col} terhadap Harga', fontweight='bold', fontsize=14)
plt.xlabel(f'{luas_col}', fontsize=12)
plt.ylabel('Estimasi Harga (Rp)', fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('output/p3_fig8.png', dpi=100, bbox_inches='tight'); plt.close()

print(f'Setiap penambahan 1 unit {luas_col}, harga naik rata-rata: '
      f'Rp {(harga_simulasi[-1] - harga_simulasi[0]) / (luas_range[-1] - luas_range[0]):,.0f}')

print('\n=== SELESAI ===')
print('Semua plot disimpan di folder output/')
