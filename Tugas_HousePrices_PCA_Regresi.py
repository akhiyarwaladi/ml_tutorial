"""
=======================================================================
TUGAS: Prediksi Harga Rumah dengan Linear Regression & PCA
=======================================================================

Metrik    : RMSLE (Root Mean Squared Logarithmic Error) -> semakin kecil semakin bagus
Dataset   : Ames Housing Dataset (harga rumah di kota Ames, Iowa, Amerika)

SKENARIO:
    Kamu diminta oleh agen properti di kota Ames, Iowa (Amerika)
    untuk membuat model prediksi harga rumah. Dataset berisi banyak
    fitur yang menggambarkan hampir setiap aspek rumah: luas, kualitas,
    tahun bangun, jumlah kamar, garasi, kolam renang, dll.

    Dengan begitu banyak fitur, apakah kita benar-benar butuh SEMUA?
    Atau bisa kita ringkas dengan PCA tanpa kehilangan akurasi?

TUGAS KALIAN:
    1. Bangun model Linear Regression biasa (pakai semua fitur numerik)
    2. Bangun model PCA + Linear Regression (fitur dikompres)
    3. Kumpulkan file submission_regresi_biasa.csv dan
       submission_pca_regresi.csv ke dosen
    4. Bandingkan: model mana yang lebih bagus? Kenapa?

=======================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
import os
import warnings
warnings.filterwarnings('ignore')

sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (14, 6)
plt.rcParams['font.size'] = 12


def rmsle(y_true, y_pred):
    """Root Mean Squared Logarithmic Error - metrik Kaggle."""
    y_pred = np.maximum(y_pred, 0)  # harga tidak boleh negatif
    return np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2))


# =========================================================================
# LANGKAH 0: PERSIAPAN DATA
# =========================================================================
print("=" * 70)
print("LANGKAH 0: PERSIAPAN DATA")
print("=" * 70)
print("""
Data sudah disediakan oleh dosen di folder: datasets/kompetisi/
  - train.csv              -> data latih (ada kolom SalePrice)
  - test.csv               -> data uji (TANPA SalePrice)
  - sample_submission.csv  -> contoh format submission
""")

DATA_DIR = "datasets/kompetisi"

required_files = ["train.csv", "test.csv", "sample_submission.csv"]
missing = [f for f in required_files if not os.path.exists(os.path.join(DATA_DIR, f))]

if missing:
    print("[!] File berikut BELUM ADA di folder datasets/kompetisi/:")
    for f in missing:
        print(f"    - {f}")
    print(f"\n    Minta file data ke dosen, lalu taruh di: {os.path.abspath(DATA_DIR)}/")
    exit()

print("[OK] Semua file ditemukan! Lanjut...\n")


# =========================================================================
# LANGKAH 1: MUAT DAN PAHAMI DATA
# =========================================================================
print("=" * 70)
print("LANGKAH 1: MUAT DAN PAHAMI DATA")
print("=" * 70)

train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
test = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
sample_sub = pd.read_csv(os.path.join(DATA_DIR, "sample_submission.csv"))

print(f"Training set  : {train.shape[0]} rumah x {train.shape[1]} kolom")
print(f"Test set      : {test.shape[0]} rumah x {test.shape[1]} kolom")
print(f"Submission    : {sample_sub.shape} -> kolom: {sample_sub.columns.tolist()}")

# Pisahkan kolom numerik dan kategorikal
target_col = 'SalePrice'
id_col = 'Id'

num_cols = [c for c in train.select_dtypes(include='number').columns
            if c not in [id_col, target_col]]
cat_cols = train.select_dtypes(include='object').columns.tolist()

print(f"\nTarget        : {target_col}")
print(f"Fitur numerik : {len(num_cols)} kolom")
print(f"Fitur kategori: {len(cat_cols)} kolom")
print(f"Total fitur   : {len(num_cols) + len(cat_cols)} kolom")

print(f"\n=== FITUR NUMERIK ({len(num_cols)}) ===")
for i, col in enumerate(num_cols, 1):
    print(f"  {i:2d}. {col}")

print(f"\n=== 5 DATA PERTAMA ===")
print(train[num_cols[:8] + [target_col]].head())

print(f"\n=== STATISTIK HARGA RUMAH ===")
print(f"  Minimum  : ${train[target_col].min():>12,.0f}")
print(f"  Rata-rata: ${train[target_col].mean():>12,.0f}")
print(f"  Median   : ${train[target_col].median():>12,.0f}")
print(f"  Maksimum : ${train[target_col].max():>12,.0f}")

input("\n>>> Tekan Enter untuk lanjut ke EDA...")


# =========================================================================
# LANGKAH 2: EXPLORATORY DATA ANALYSIS
# =========================================================================
print("\n" + "=" * 70)
print("LANGKAH 2: EXPLORATORY DATA ANALYSIS")
print("=" * 70)

# Distribusi harga
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].hist(train[target_col], bins=50, color='steelblue', edgecolor='white', alpha=0.8)
axes[0].axvline(train[target_col].median(), color='red', linestyle='--',
                label=f'Median: ${train[target_col].median():,.0f}')
axes[0].set_title('Distribusi Harga Rumah', fontweight='bold', fontsize=13)
axes[0].set_xlabel('SalePrice ($)')
axes[0].set_ylabel('Jumlah')
axes[0].legend()

axes[1].hist(np.log1p(train[target_col]), bins=50, color='#2ecc71', edgecolor='white', alpha=0.8)
axes[1].set_title('Distribusi Log(Harga) - Lebih Simetris', fontweight='bold', fontsize=13)
axes[1].set_xlabel('Log(SalePrice)')
axes[1].set_ylabel('Jumlah')

plt.suptitle('Kenapa pakai Log? Karena distribusi harga sangat miring (skewed)',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

# Missing values
print("\n=== MISSING VALUES (FITUR NUMERIK) ===")
missing = train[num_cols].isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)
if len(missing) > 0:
    for col, count in missing.items():
        pct = count / len(train) * 100
        print(f"  {col:20s}: {count:4d} missing ({pct:.1f}%)")
else:
    print("  Tidak ada missing values!")

# Top 10 korelasi dengan SalePrice
print("\n=== TOP 10 FITUR PALING BERKORELASI DENGAN HARGA ===")
corr_with_price = train[num_cols + [target_col]].corr()[target_col].drop(target_col)
top_corr = corr_with_price.abs().sort_values(ascending=False).head(10)

for i, (col, corr_val) in enumerate(top_corr.items(), 1):
    actual_corr = corr_with_price[col]
    bar = '#' * int(abs(actual_corr) * 30)
    sign = '+' if actual_corr > 0 else '-'
    print(f"  {i:2d}. {col:20s}: {sign}{abs(actual_corr):.3f}  {bar}")

# Visualisasi korelasi
fig, ax = plt.subplots(figsize=(12, 5))
top10_cols = top_corr.index.tolist()
colors = ['#2ecc71' if corr_with_price[c] > 0 else '#e74c3c' for c in top10_cols]
ax.barh(range(len(top10_cols)), [corr_with_price[c] for c in top10_cols],
        color=colors, height=0.6)
ax.set_yticks(range(len(top10_cols)))
ax.set_yticklabels(top10_cols)
ax.set_xlabel('Korelasi dengan SalePrice')
ax.set_title('Top 10 Fitur Paling Berkorelasi dengan Harga Rumah', fontweight='bold', fontsize=13)
ax.axvline(x=0, color='black', linewidth=0.5)
ax.invert_yaxis()
plt.tight_layout()
plt.show()

# Heatmap korelasi antar fitur (top 10 + target)
plt.figure(figsize=(10, 8))
corr_matrix = train[top10_cols + [target_col]].corr()
sns.heatmap(corr_matrix, annot=True, cmap='RdBu_r', center=0, fmt='.2f',
            linewidths=0.5, linecolor='white', vmin=-1, vmax=1)
plt.title('Korelasi Antar Fitur Top 10 + Harga\n(Perhatikan: banyak fitur yang saling berkorelasi!)',
          fontweight='bold', fontsize=13)
plt.tight_layout()
plt.show()

print("\nPerhatikan banyak fitur yang SALING BERKORELASI (multikolinearitas)!")
print("Contoh: GarageArea <-> GarageCars, TotalBsmtSF <-> 1stFlrSF")
print("Inilah kenapa PCA berguna: menghilangkan redundansi antar fitur.")

input("\n>>> Tekan Enter untuk lanjut ke Preprocessing...")


# =========================================================================
# LANGKAH 3: PREPROCESSING
# =========================================================================
print("\n" + "=" * 70)
print("LANGKAH 3: PREPROCESSING")
print("=" * 70)
print("""
Untuk tutorial ini, kita fokus pada FITUR NUMERIK saja.
(Fitur kategorikal memerlukan encoding yang lebih kompleks)

Langkah preprocessing:
  1. Ambil fitur numerik saja
  2. Isi missing values dengan median
  3. Split menjadi training dan validation set
""")

# Ambil fitur numerik
X_full = train[num_cols].copy()
y_full = train[target_col].copy()
X_test_final = test[num_cols].copy()

# Isi missing values dengan median
for col in num_cols:
    median_val = X_full[col].median()
    X_full[col] = X_full[col].fillna(median_val)
    X_test_final[col] = X_test_final[col].fillna(median_val)

print(f"Fitur numerik      : {len(num_cols)} kolom")
print(f"Training data      : {X_full.shape}")
print(f"Test data (Kaggle) : {X_test_final.shape}")
print(f"Missing values     : {X_full.isnull().sum().sum()} (harus 0)")

# Split untuk evaluasi lokal (80% train, 20% validation)
X_train, X_val, y_train, y_val = train_test_split(
    X_full, y_full, test_size=0.2, random_state=42
)

print(f"\nSplit data (evaluasi lokal):")
print(f"  Training   : {len(X_train)} rumah (80%)")
print(f"  Validation : {len(X_val)} rumah (20%)")

input("\n>>> Tekan Enter untuk lanjut ke Model 1: Regresi Biasa...")


# =========================================================================
# LANGKAH 4: MODEL 1 - LINEAR REGRESSION BIASA
# =========================================================================
print("\n" + "=" * 70)
print("LANGKAH 4: MODEL 1 - LINEAR REGRESSION BIASA")
print("=" * 70)
print(f"Menggunakan semua {len(num_cols)} fitur numerik asli\n")

model_biasa = LinearRegression()
model_biasa.fit(X_train, y_train)

# Prediksi validation
val_pred_biasa = model_biasa.predict(X_val)
val_pred_biasa = np.maximum(val_pred_biasa, 0)  # harga >= 0

# Evaluasi
mae_biasa = mean_absolute_error(y_val, val_pred_biasa)
rmse_biasa = np.sqrt(mean_squared_error(y_val, val_pred_biasa))
rmsle_biasa = rmsle(y_val, val_pred_biasa)

print(f"=== EVALUASI MODEL 1: REGRESI BIASA ({len(num_cols)} fitur) ===")
print(f"MAE   : ${mae_biasa:>12,.0f}  (rata-rata meleset ${mae_biasa:,.0f})")
print(f"RMSE  : ${rmse_biasa:>12,.0f}")
print(f"RMSLE : {rmsle_biasa:>12.5f}  <- metrik Kaggle (semakin kecil semakin bagus)")

# Koefisien regresi
print(f"\n=== TOP 10 KOEFISIEN REGRESI (pengaruh terbesar) ===")
coef_df = pd.DataFrame({
    'Fitur': num_cols,
    'Koefisien': model_biasa.coef_
}).sort_values('Koefisien', key=abs, ascending=False)

for i, (_, row) in enumerate(coef_df.head(10).iterrows(), 1):
    arah = "naik" if row['Koefisien'] > 0 else "turun"
    print(f"  {i:2d}. {row['Fitur']:20s}: {row['Koefisien']:>12.2f}  "
          f"(+1 unit -> harga {arah} ${abs(row['Koefisien']):,.0f})")

# Visualisasi
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

axes[0].scatter(y_val, val_pred_biasa, alpha=0.5, s=30, color='steelblue', edgecolors='white')
axes[0].plot([y_val.min(), y_val.max()], [y_val.min(), y_val.max()],
             'r--', linewidth=2, label='Prediksi Sempurna')
axes[0].set_title(f'Regresi Biasa: Aktual vs Prediksi\nRMSLE = {rmsle_biasa:.5f}',
                  fontweight='bold', fontsize=13)
axes[0].set_xlabel('Harga Aktual ($)')
axes[0].set_ylabel('Harga Prediksi ($)')
axes[0].legend()

residuals = y_val - val_pred_biasa
axes[1].hist(residuals, bins=40, color='steelblue', edgecolor='white', alpha=0.8)
axes[1].axvline(x=0, color='red', linestyle='--', linewidth=2)
axes[1].set_title('Distribusi Error (Residual)', fontweight='bold', fontsize=13)
axes[1].set_xlabel('Error = Aktual - Prediksi ($)')
axes[1].set_ylabel('Jumlah')

plt.suptitle('Model 1: Linear Regression Biasa', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.show()

# Buat submission Model 1
model_biasa_full = LinearRegression()
model_biasa_full.fit(X_full, y_full)
test_pred_biasa = model_biasa_full.predict(X_test_final)
test_pred_biasa = np.maximum(test_pred_biasa, 0)

submission_1 = pd.DataFrame({
    'Id': test[id_col],
    'SalePrice': test_pred_biasa
})

output_dir = "output"
os.makedirs(output_dir, exist_ok=True)
submission_1.to_csv(os.path.join(output_dir, "submission_regresi_biasa.csv"), index=False)

print(f"\nFile submission: output/submission_regresi_biasa.csv")
print(submission_1.head())

input("\n>>> Tekan Enter untuk lanjut ke Model 2: PCA + Regresi...")


# =========================================================================
# LANGKAH 5: MODEL 2 - PCA + LINEAR REGRESSION
# =========================================================================
print("\n" + "=" * 70)
print("LANGKAH 5: MODEL 2 - PCA + LINEAR REGRESSION")
print("=" * 70)
print(f"""
Alur PCA + Regresi:
  1. Standardisasi  (agar semua fitur setara skalanya)
  2. PCA            (kompres {len(num_cols)} fitur -> beberapa komponen Z)
  3. Regresi        (pakai Z sebagai input, bukan fitur asli)

Ingat: PCA butuh standardisasi karena sensitif terhadap skala!
  - LotArea bisa bernilai 1.000-200.000
  - FullBath bernilai 0-3
  Tanpa standardisasi, LotArea akan mendominasi PCA.
""")

# === TAHAP 1: STANDARDISASI ===
print("--- Tahap 1: Standardisasi ---")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # fit + transform pada TRAINING
X_val_scaled = scaler.transform(X_val)             # transform saja pada VALIDATION

print(f"  Sebelum: LotArea mean={X_train['LotArea'].mean():.0f}, OverallQual mean={X_train['OverallQual'].mean():.1f}")
print(f"  Sesudah: LotArea mean={X_train_scaled[:, num_cols.index('LotArea')].mean():.4f}, "
      f"OverallQual mean={X_train_scaled[:, num_cols.index('OverallQual')].mean():.4f}")
print(f"  Semua fitur sekarang berskala sama (mean~0, std~1)")


# === TAHAP 2: PCA - TENTUKAN JUMLAH KOMPONEN ===
print("\n--- Tahap 2: PCA ---")

pca_full = PCA(n_components=len(num_cols))
pca_full.fit(X_train_scaled)

# Scree plot
fig, axes = plt.subplots(1, 2, figsize=(16, 5))

variance = pca_full.explained_variance_ratio_ * 100
cumvar = np.cumsum(variance)

# Individual variance
axes[0].bar(range(1, len(variance)+1), variance, color='steelblue',
            edgecolor='white', alpha=0.8)
axes[0].set_title('Scree Plot: Variance per Komponen', fontweight='bold', fontsize=13)
axes[0].set_xlabel('Principal Component')
axes[0].set_ylabel('Variance Explained (%)')
axes[0].set_xlim(0, len(variance)+1)

# Cumulative
axes[1].plot(range(1, len(cumvar)+1), cumvar, 'bo-', markersize=4, linewidth=1.5)
axes[1].axhline(y=90, color='red', linestyle='--', linewidth=1.5, label='90% threshold')
axes[1].axhline(y=95, color='orange', linestyle='--', linewidth=1.5, label='95% threshold')
axes[1].fill_between(range(1, len(cumvar)+1), cumvar, alpha=0.1, color='blue')
axes[1].set_title('Kumulatif Variance Explained', fontweight='bold', fontsize=13)
axes[1].set_xlabel('Jumlah Komponen PCA')
axes[1].set_ylabel('Cumulative Variance (%)')
axes[1].set_ylim(0, 105)
axes[1].legend()

# Tandai threshold
n90 = int(np.argmax(cumvar >= 90) + 1)
n95 = int(np.argmax(cumvar >= 95) + 1)
axes[1].axvline(x=n90, color='red', linestyle=':', alpha=0.5)
axes[1].axvline(x=n95, color='orange', linestyle=':', alpha=0.5)
axes[1].text(n90 + 0.5, 40, f'{n90} komponen\n= {cumvar[n90-1]:.1f}%',
             fontsize=9, color='red', fontweight='bold')
axes[1].text(n95 + 0.5, 25, f'{n95} komponen\n= {cumvar[n95-1]:.1f}%',
             fontsize=9, color='orange', fontweight='bold')

plt.suptitle(f'Berapa komponen PCA yang cukup? (dari {len(num_cols)} fitur asli)',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

print(f"\n=== VARIANCE EXPLAINED ===")
print(f"{'Komponen':>10} {'Variance':>12} {'Kumulatif':>12}  Visual")
print("-" * 55)
for i in range(min(15, len(variance))):
    bar = '#' * int(variance[i] * 2)
    marker = " <-- 90%" if i == n90-1 else ""
    print(f"  PC{i+1:>5} {variance[i]:>10.2f}% {cumvar[i]:>10.2f}%  {bar}{marker}")
if len(variance) > 15:
    print(f"  ... ({len(variance) - 15} komponen lagi)")

n_komponen = n90
print(f"\nDipilih: {n_komponen} komponen (>= 90% variance)")
print(f"Artinya: {len(num_cols)} fitur dikompres menjadi {n_komponen} komponen!")
print(f"Pengurangan dimensi: {len(num_cols)} -> {n_komponen} ({(1-n_komponen/len(num_cols))*100:.0f}% lebih sedikit)")


# === TAHAP 2b: TRANSFORMASI PCA ===
pca = PCA(n_components=n_komponen)
Z_train = pca.fit_transform(X_train_scaled)    # fit + transform TRAINING
Z_val = pca.transform(X_val_scaled)             # transform saja VALIDATION

print(f"\nTransformasi PCA:")
print(f"  Training  : {X_train_scaled.shape} -> {Z_train.shape}")
print(f"  Validation: {X_val_scaled.shape} -> {Z_val.shape}")

# PCA Loadings (komponen apa saja yang penting)
print(f"\n=== APA ISI SETIAP KOMPONEN? (Top 3 fitur per PC) ===")
for i in range(min(5, n_komponen)):
    loadings = pd.Series(pca.components_[i], index=num_cols)
    top3 = loadings.abs().sort_values(ascending=False).head(3)
    fitur_str = ", ".join([f"{name}({loadings[name]:+.2f})" for name in top3.index])
    print(f"  PC{i+1}: {fitur_str}")


# === TAHAP 3: REGRESI DENGAN KOMPONEN PCA ===
print(f"\n--- Tahap 3: Regresi dengan {n_komponen} komponen PCA ---")

model_pca = LinearRegression()
model_pca.fit(Z_train, y_train)

val_pred_pca = model_pca.predict(Z_val)
val_pred_pca = np.maximum(val_pred_pca, 0)

mae_pca = mean_absolute_error(y_val, val_pred_pca)
rmse_pca = np.sqrt(mean_squared_error(y_val, val_pred_pca))
rmsle_pca = rmsle(y_val, val_pred_pca)

print(f"\n=== EVALUASI MODEL 2: PCA + REGRESI ({n_komponen} komponen) ===")
print(f"MAE   : ${mae_pca:>12,.0f}  (rata-rata meleset ${mae_pca:,.0f})")
print(f"RMSE  : ${rmse_pca:>12,.0f}")
print(f"RMSLE : {rmsle_pca:>12.5f}  <- metrik Kaggle")

# Visualisasi
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

axes[0].scatter(y_val, val_pred_pca, alpha=0.5, s=30, color='#2ecc71', edgecolors='white')
axes[0].plot([y_val.min(), y_val.max()], [y_val.min(), y_val.max()],
             'r--', linewidth=2, label='Prediksi Sempurna')
axes[0].set_title(f'PCA + Regresi: Aktual vs Prediksi\nRMSLE = {rmsle_pca:.5f}',
                  fontweight='bold', fontsize=13)
axes[0].set_xlabel('Harga Aktual ($)')
axes[0].set_ylabel('Harga Prediksi ($)')
axes[0].legend()

residuals_pca = y_val - val_pred_pca
axes[1].hist(residuals_pca, bins=40, color='#2ecc71', edgecolor='white', alpha=0.8)
axes[1].axvline(x=0, color='red', linestyle='--', linewidth=2)
axes[1].set_title('Distribusi Error (Residual)', fontweight='bold', fontsize=13)
axes[1].set_xlabel('Error = Aktual - Prediksi ($)')
axes[1].set_ylabel('Jumlah')

plt.suptitle(f'Model 2: PCA ({n_komponen} komponen) + Linear Regression',
             fontsize=15, fontweight='bold')
plt.tight_layout()
plt.show()

# Buat submission Model 2
# PENTING: fit ulang scaler, PCA, dan model dengan SEMUA training data
scaler_full = StandardScaler()
X_full_scaled = scaler_full.fit_transform(X_full)
X_test_scaled = scaler_full.transform(X_test_final)

pca_full_model = PCA(n_components=n_komponen)
Z_full = pca_full_model.fit_transform(X_full_scaled)
Z_test = pca_full_model.transform(X_test_scaled)

model_pca_full = LinearRegression()
model_pca_full.fit(Z_full, y_full)
test_pred_pca = model_pca_full.predict(Z_test)
test_pred_pca = np.maximum(test_pred_pca, 0)

submission_2 = pd.DataFrame({
    'Id': test[id_col],
    'SalePrice': test_pred_pca
})
submission_2.to_csv(os.path.join(output_dir, "submission_pca_regresi.csv"), index=False)

print(f"\nFile submission: output/submission_pca_regresi.csv")
print(submission_2.head())

input("\n>>> Tekan Enter untuk lanjut ke Perbandingan...")


# =========================================================================
# LANGKAH 6: PERBANDINGAN KEDUA MODEL
# =========================================================================
print("\n" + "=" * 70)
print("LANGKAH 6: PERBANDINGAN KEDUA MODEL")
print("=" * 70)

print(f"""
{'':=<65}
{'Metrik':<20} {'Regresi Biasa':>20} {'PCA + Regresi':>20}
{'':=<65}
{'MAE':<20} {'${:>,.0f}'.format(mae_biasa):>20} {'${:>,.0f}'.format(mae_pca):>20}
{'RMSE':<20} {'${:>,.0f}'.format(rmse_biasa):>20} {'${:>,.0f}'.format(rmse_pca):>20}
{'RMSLE (Kaggle)':<20} {rmsle_biasa:>20.5f} {rmsle_pca:>20.5f}
{'Jumlah fitur':<20} {f'{len(num_cols)} fitur':>20} {f'{n_komponen} komponen':>20}
{'':=<65}
""")

# Visualisasi perbandingan
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Scatter: Regresi Biasa
axes[0].scatter(y_val, val_pred_biasa, alpha=0.4, s=25, color='steelblue', edgecolors='white')
axes[0].plot([y_val.min(), y_val.max()], [y_val.min(), y_val.max()], 'r--', linewidth=2)
axes[0].set_title(f'Regresi Biasa\nRMSLE={rmsle_biasa:.5f}\n{len(num_cols)} fitur',
                  fontweight='bold', fontsize=11)
axes[0].set_xlabel('Harga Aktual ($)')
axes[0].set_ylabel('Harga Prediksi ($)')

# Scatter: PCA + Regresi
axes[1].scatter(y_val, val_pred_pca, alpha=0.4, s=25, color='#2ecc71', edgecolors='white')
axes[1].plot([y_val.min(), y_val.max()], [y_val.min(), y_val.max()], 'r--', linewidth=2)
axes[1].set_title(f'PCA + Regresi\nRMSLE={rmsle_pca:.5f}\n{n_komponen} komponen',
                  fontweight='bold', fontsize=11)
axes[1].set_xlabel('Harga Aktual ($)')
axes[1].set_ylabel('Harga Prediksi ($)')

# Bar chart RMSLE
metrik_names = ['MAE', 'RMSE', 'RMSLE']
vals_biasa = [mae_biasa, rmse_biasa, rmsle_biasa]
vals_pca = [mae_pca, rmse_pca, rmsle_pca]

x = np.arange(3)
width = 0.35
bars1 = axes[2].bar(x - width/2, vals_biasa, width, label='Regresi Biasa', color='steelblue')
bars2 = axes[2].bar(x + width/2, vals_pca, width, label='PCA + Regresi', color='#2ecc71')
axes[2].set_xticks(x)
axes[2].set_xticklabels(metrik_names)
axes[2].set_title('Perbandingan Metrik', fontweight='bold', fontsize=11)
axes[2].legend()
# Karena skala MAE/RMSE jauh beda dari RMSLE, pakai log scale
axes[2].set_yscale('log')
axes[2].set_ylabel('Nilai (log scale)')

plt.suptitle('Perbandingan: Regresi Biasa vs PCA + Regresi', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

winner = "PCA + Regresi" if rmsle_pca < rmsle_biasa else "Regresi Biasa"
print(f"Model terbaik (lokal): {winner}")
if winner == "PCA + Regresi":
    print(f"  PCA berhasil mengkompres {len(num_cols)} fitur menjadi {n_komponen} komponen")
    print(f"  dengan RMSLE yang lebih baik!")
else:
    print(f"  Regresi biasa sedikit lebih baik, tapi PCA tetap kompetitif")
    print(f"  dengan hanya {n_komponen} komponen (vs {len(num_cols)} fitur).")


# =========================================================================
# LANGKAH 7: CARA SUBMIT KE KAGGLE
# =========================================================================
print("\n" + "=" * 70)
print("LANGKAH 7: PENGUMPULAN TUGAS")
print("=" * 70)
print(f"""
File submission yang sudah dibuat:
  1. output/submission_regresi_biasa.csv  -> hasil model regresi biasa
  2. output/submission_pca_regresi.csv    -> hasil model PCA + regresi

YANG HARUS DIKUMPULKAN:
  1. Kedua file submission di atas
  2. File Python ini (yang sudah dijalankan)
  3. Jawab pertanyaan tugas di bawah
""")

print("=" * 70)
print("PERTANYAAN TUGAS")
print("=" * 70)
print(f"""
Jawab pertanyaan berikut:

1. Berapa RMSLE validasi lokal yang kalian dapat?
   - Regresi Biasa: RMSLE = ___
   - PCA + Regresi: RMSLE = ___

2. Model mana yang skornya lebih baik (RMSLE lebih kecil)?
   Jawab: ___

3. Berapa komponen PCA yang digunakan?
   ___ komponen (dari {len(num_cols)} fitur numerik)
   Berapa persen variance yang tertangkap? ____%

4. Kenapa kita perlu STANDARDISASI data sebelum PCA?
   Jawab: ___

5. Ketika memprediksi data test (data baru), kenapa kita pakai
   transform() dan BUKAN fit_transform()?
   Jawab: ___

6. Lihat heatmap korelasi antar fitur. Sebutkan 2 pasang fitur
   yang berkorelasi tinggi! Kenapa hal ini membuat PCA berguna?
   Jawab: ___

7. [BONUS] Coba ubah jumlah komponen PCA menjadi 5, 10, 15, 20.
   Pada jumlah berapa RMSLE paling optimal?
   Jawab: ___

8. [BONUS] Menurut kalian, apa kelemahan Linear Regression untuk
   data ini? Model apa yang mungkin lebih baik?
   Jawab: ___
""")

print("Selamat mengerjakan!")
