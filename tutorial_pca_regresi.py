"""
Tutorial: Linear Regression & PCA (Principal Component Analysis)
================================================================
Dari Regresi Biasa Sampai Prediksi dengan PCA

Alur Tutorial:
  BAGIAN 1: Regresi Linear Biasa
    1. Bangun model regresi
    2. Masukkan data baru -> prediksi

  BAGIAN 2: PCA + Regresi
    3. Data yang sama -> PCA -> dapatkan komponen utama (Z)
    4. Bangun model regresi dari hasil PCA
    5. Data baru? -> Transformasi ke Z dulu -> masukkan ke model regresi PCA
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 12


# =============================================================================
# PERSIAPAN DATASET
# =============================================================================

def buat_dataset(n=200, seed=42):
    """Buat dataset sintetis: 200 mahasiswa, 5 fitur, target = IPK."""
    np.random.seed(seed)
    rajin = np.random.normal(0, 1, n)
    bakat = np.random.normal(0, 1, n)
    noise = lambda std: np.random.normal(0, std, n)

    data = {
        'Jam_Belajar': np.clip(16 + 7*rajin + 2*bakat + noise(2), 2, 30),
        'Nilai_Tugas': np.clip(70 + 12*rajin + 8*bakat + noise(5), 40, 100),
        'Kehadiran':   np.clip(75 + 10*rajin + 3*bakat + noise(4), 50, 100),
        'Jam_Tidur':   np.clip(6.5 + 0.5*rajin + 0.8*bakat + noise(0.5), 4, 9),
        'Motivasi':    np.clip(5.5 + 2*rajin + 0.5*bakat + noise(0.8), 1, 10),
    }
    df = pd.DataFrame({k: np.round(v, 1) for k, v in data.items()})
    ipk = (0.03*df['Jam_Belajar'] + 0.015*df['Nilai_Tugas'] +
           0.01*df['Kehadiran'] + 0.05*df['Jam_Tidur'] +
           0.04*df['Motivasi'] + noise(0.1))
    df['IPK'] = np.round(np.clip(ipk, 1.0, 4.0), 2)
    return df


print("=" * 70)
print("PERSIAPAN DATASET: Data Performa Mahasiswa")
print("=" * 70)

df = buat_dataset()
print(f"Dataset: {df.shape[0]} mahasiswa, {df.shape[1]} kolom\n")
print(df.head(10))
print()

# Pisahkan X dan Y
fitur = ['Jam_Belajar', 'Nilai_Tugas', 'Kehadiran', 'Jam_Tidur', 'Motivasi']
X = df[fitur]
y = df['IPK']

# Split data: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Data Training : {X_train.shape[0]} mahasiswa")
print(f"Data Testing  : {X_test.shape[0]} mahasiswa")
print(f"Jumlah fitur  : {X_train.shape[1]}")

# Heatmap korelasi (motivasi kenapa PCA berguna)
plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(), annot=True, cmap='RdBu_r', center=0, fmt='.2f',
            linewidths=1, linecolor='white', vmin=-1, vmax=1)
plt.title('Korelasi Antar Variabel', fontweight='bold', fontsize=14)
plt.tight_layout()
plt.show()

input("\n>>> Tekan Enter untuk lanjut ke BAGIAN 1: Regresi Linear Biasa...")


# =============================================================================
# BAGIAN 1: REGRESI LINEAR BIASA
# =============================================================================
print("\n" + "=" * 70)
print("BAGIAN 1: REGRESI LINEAR BIASA")
print("=" * 70)

# --- Langkah 1: Bangun Model Regresi ---
print("\n--- Langkah 1: Bangun Model Regresi ---")

model_biasa = LinearRegression()
model_biasa.fit(X_train, y_train)

print(f"\nPersamaan regresi:")
print(f"  IPK = {model_biasa.intercept_:.4f}")
for nama, koef in zip(fitur, model_biasa.coef_):
    tanda = '+' if koef >= 0 else '-'
    print(f"        {tanda} {abs(koef):.4f} x {nama}")

# Evaluasi
y_pred_biasa = model_biasa.predict(X_test)

r2 = r2_score(y_test, y_pred_biasa)
mae = mean_absolute_error(y_test, y_pred_biasa)
rmse = np.sqrt(mean_squared_error(y_test, y_pred_biasa))

print(f"\n=== EVALUASI MODEL REGRESI BIASA ===")
print(f"R-squared (R2) : {r2:.4f}  -> model menjelaskan {r2*100:.1f}% variasi IPK")
print(f"MAE            : {mae:.4f}  -> rata-rata meleset {mae:.4f} poin IPK")
print(f"RMSE           : {rmse:.4f}")


# --- Langkah 2: Prediksi dengan Data Baru ---
print("\n--- Langkah 2: Prediksi Data Baru (Regresi Biasa) ---")

data_baru = pd.DataFrame({
    'Jam_Belajar': [15, 5, 25],
    'Nilai_Tugas': [80, 50, 95],
    'Kehadiran': [90, 60, 98],
    'Jam_Tidur': [7, 5, 8],
    'Motivasi': [8, 3, 9]
}, index=['Mahasiswa A', 'Mahasiswa B', 'Mahasiswa C'])

print("\n=== DATA MAHASISWA BARU ===")
print(data_baru)

prediksi_biasa = model_biasa.predict(data_baru)

print("\n=== PREDIKSI IPK (REGRESI BIASA) ===")
for nama, ipk_pred in zip(data_baru.index, prediksi_biasa):
    print(f"  {nama}: IPK = {ipk_pred:.2f}")

print("\n--- Cara kerjanya sederhana: ---")
print("   Data baru -> masukkan ke persamaan regresi -> dapat prediksi")

input("\n>>> Tekan Enter untuk lanjut ke BAGIAN 2: PCA + Regresi...")


# =============================================================================
# BAGIAN 2: PCA + REGRESI
# =============================================================================
print("\n" + "=" * 70)
print("BAGIAN 2: PCA + REGRESI")
print("=" * 70)

print("""
Apa itu PCA (Principal Component Analysis)?
--------------------------------------------
PCA = teknik untuk MEREDUKSI DIMENSI data.

Bayangkan punya 5 variabel (X1-X5). PCA mengubahnya menjadi
komponen-komponen baru (Z) yang:
  1. Jumlahnya lebih sedikit (misal: 5 variabel -> 2 komponen)
  2. Tetap menangkap informasi penting dari data asli
  3. Saling TIDAK BERKORELASI (independen satu sama lain)

  SEBELUM PCA:                    SETELAH PCA:
  X1 (Jam Belajar)                Z1 (Komponen Utama 1)
  X2 (Nilai Tugas)    ----PCA---> Z2 (Komponen Utama 2)
  X3 (Kehadiran)
  X4 (Jam Tidur)                  5 variabel -> 2 komponen
  X5 (Motivasi)                   tapi informasi tetap terjaga!
""")

# --- Langkah 3a: Standardisasi Data ---
print("--- Langkah 3a: Standardisasi Data ---")
print("PENTING: Sebelum PCA, data HARUS di-standardisasi!")
print("Kenapa? PCA sensitif terhadap skala variabel.\n")

scaler = StandardScaler()

# PENTING: fit hanya pada data TRAINING
X_train_scaled = scaler.fit_transform(X_train)   # fit + transform
X_test_scaled = scaler.transform(X_test)          # transform saja

print("=== SEBELUM STANDARDISASI (5 data pertama) ===")
print(pd.DataFrame(X_train.values[:5], columns=fitur).to_string(index=False))

print("\n=== SESUDAH STANDARDISASI (5 data pertama) ===")
print(pd.DataFrame(X_train_scaled[:5], columns=fitur).round(3).to_string(index=False))


# --- Langkah 3b: Terapkan PCA (lihat semua komponen dulu) ---
print("\n\n--- Langkah 3b: Terapkan PCA ---")

pca_full = PCA(n_components=5)
pca_full.fit(X_train_scaled)

print("\n=== VARIANCE EXPLAINED SETIAP KOMPONEN ===")
print(f"{'Komponen':>12} {'Variance':>12} {'Kumulatif':>12}  Visual")
print("-" * 60)

cumulative = 0
for i, var in enumerate(pca_full.explained_variance_ratio_):
    cumulative += var
    bar = '#' * int(var * 50)
    print(f"  PC{i+1:>8} {var*100:>10.2f}% {cumulative*100:>10.2f}%  {bar}")

# Scree plot (1 panel - kumulatif saja)
variance = pca_full.explained_variance_ratio_ * 100
cumvar = np.cumsum(variance)
komponen = [f'PC{i+1}' for i in range(5)]

plt.figure(figsize=(8, 5))
plt.bar(komponen, variance, color='steelblue', edgecolor='white',
        linewidth=2, alpha=0.7, label='Per komponen')
plt.plot(komponen, cumvar, 'ro-', linewidth=2, markersize=10, label='Kumulatif')
plt.axhline(y=80, color='gray', linestyle='--', alpha=0.5, label='80% threshold')
plt.title('Scree Plot: Variance Explained per Komponen', fontweight='bold', fontsize=14)
plt.xlabel('Principal Component')
plt.ylabel('Variance Explained (%)')
plt.ylim(0, 105)
plt.legend(fontsize=11)
for i, (v, cv) in enumerate(zip(variance, cumvar)):
    plt.text(i, v + 1.5, f'{v:.1f}%', ha='center', fontsize=9)
    plt.text(i, cv + 1.5, f'{cv:.1f}%', ha='center', fontsize=9, color='red')
plt.tight_layout()
plt.show()

n_komponen = np.argmax(cumvar >= 80) + 1
print(f"\nPilihan: {n_komponen} komponen sudah menjelaskan >= 80% variance")


# --- Langkah 3c: Transformasi ke komponen PCA ---
print("\n--- Langkah 3c: Transformasi Data ke Komponen PCA ---")

n_komponen_pilihan = 2
print(f"Kita pilih {n_komponen_pilihan} komponen untuk tutorial ini")

pca = PCA(n_components=n_komponen_pilihan)

# PENTING: fit hanya pada data TRAINING!
Z_train = pca.fit_transform(X_train_scaled)    # fit + transform
Z_test = pca.transform(X_test_scaled)           # transform saja

print(f"\nData training asli   : {X_train_scaled.shape}  (160 x 5)")
print(f"Data training PCA (Z): {Z_train.shape}  (160 x {n_komponen_pilihan})")

print("\n=== 5 DATA PERTAMA SETELAH PCA ===")
kolom_z = [f'Z{i+1} (PC{i+1})' for i in range(n_komponen_pilihan)]
print(pd.DataFrame(Z_train[:5], columns=kolom_z).round(3).to_string(index=False))
print(f"\nVariance explained: {pca.explained_variance_ratio_.sum()*100:.1f}%")

# Loading (tabel saja)
print("\n=== PCA LOADING (Komposisi Setiap Komponen) ===")
loadings = pd.DataFrame(
    pca.components_.T,
    columns=[f'PC{i+1}' for i in range(n_komponen_pilihan)],
    index=fitur
)
print(loadings.round(3))

input("\n>>> Tekan Enter untuk lanjut ke BAGIAN 3: Regresi PCA + Perbandingan...")


# =============================================================================
# BAGIAN 3: REGRESI PCA + PERBANDINGAN
# =============================================================================
print("\n--- Langkah 4: Bangun Model Regresi dengan PCA ---")

model_pca = LinearRegression()
model_pca.fit(Z_train, y_train)  # Training pakai Z (hasil PCA)

print(f"\nPersamaan regresi PCA:")
print(f"  IPK = {model_pca.intercept_:.4f}", end='')
for i, koef in enumerate(model_pca.coef_):
    tanda = '+' if koef >= 0 else '-'
    print(f" {tanda} {abs(koef):.4f} x Z{i+1}", end='')
print()

# Evaluasi
y_pred_pca = model_pca.predict(Z_test)

r2_pca = r2_score(y_test, y_pred_pca)
mae_pca = mean_absolute_error(y_test, y_pred_pca)
rmse_pca = np.sqrt(mean_squared_error(y_test, y_pred_pca))

print(f"\n=== EVALUASI MODEL REGRESI PCA ===")
print(f"R-squared (R2) : {r2_pca:.4f}  -> model menjelaskan {r2_pca*100:.1f}% variasi IPK")
print(f"MAE            : {mae_pca:.4f}  -> rata-rata meleset {mae_pca:.4f} poin IPK")
print(f"RMSE           : {rmse_pca:.4f}")


# --- Perbandingan ---
print("\n" + "=" * 60)
print("PERBANDINGAN: REGRESI BIASA vs REGRESI PCA")
print("=" * 60)
print(f"\n{'Metrik':<20} {'Regresi Biasa':>15} {'Regresi PCA':>15}")
print("-" * 52)
print(f"{'R-squared':<20} {r2:>15.4f} {r2_pca:>15.4f}")
print(f"{'MAE':<20} {mae:>15.4f} {mae_pca:>15.4f}")
print(f"{'RMSE':<20} {rmse:>15.4f} {rmse_pca:>15.4f}")
print(f"{'Jumlah variabel':<20} {'5 (X1-X5)':>15} {f'{n_komponen_pilihan} (Z1-Z{n_komponen_pilihan})':>15}")

# Visualisasi perbandingan (side-by-side)
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

axes[0].scatter(y_test, y_pred_biasa, alpha=0.6, color='steelblue', s=60, edgecolors='white')
axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', linewidth=2)
axes[0].set_title(f'Regresi Biasa (R2={r2:.4f})\n5 variabel asli', fontweight='bold', fontsize=13)
axes[0].set_xlabel('IPK Aktual')
axes[0].set_ylabel('IPK Prediksi')

axes[1].scatter(y_test, y_pred_pca, alpha=0.6, color='#2ecc71', s=60, edgecolors='white')
axes[1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', linewidth=2)
axes[1].set_title(f'Regresi PCA (R2={r2_pca:.4f})\n{n_komponen_pilihan} komponen PCA', fontweight='bold', fontsize=13)
axes[1].set_xlabel('IPK Aktual')
axes[1].set_ylabel('IPK Prediksi')

plt.suptitle('Perbandingan: Regresi Biasa vs Regresi PCA', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.show()

input("\n>>> Tekan Enter untuk lanjut ke BAGIAN 4: Prediksi Data Baru dengan PCA...")


# =============================================================================
# BAGIAN 4: PREDIKSI DATA BARU DENGAN MODEL PCA
# =============================================================================
print("\n" + "=" * 70)
print("BAGIAN 4: PREDIKSI DATA BARU DENGAN MODEL PCA")
print("=" * 70)

print("""
PENTING! Untuk prediksi data baru dengan model PCA, TIDAK BISA
langsung masukkan data asli. Harus melalui 3 tahap:

  Data Baru (X)  ->  Standardisasi  ->  Transformasi PCA  ->  Prediksi
   [X1..X5]         [X_std]            [Z1, Z2]              [IPK]
                    (pakai scaler      (pakai PCA            (pakai model
                     yang SAMA)         yang SAMA)            regresi PCA)
""")

print("=== DATA MAHASISWA BARU ===")
print(data_baru)

# STEP 1: Standardisasi
print("\n" + "-" * 50)
print("STEP 1: Standardisasi data baru (pakai scaler yang SAMA)")
print("-" * 50)
data_baru_scaled = scaler.transform(data_baru)   # BUKAN fit_transform!
print(pd.DataFrame(data_baru_scaled, columns=fitur,
                    index=data_baru.index).round(3))

# STEP 2: Transformasi ke Z
print("\n" + "-" * 50)
print("STEP 2: Transformasi ke Z (pakai PCA yang SAMA)")
print("-" * 50)
Z_baru = pca.transform(data_baru_scaled)          # BUKAN fit_transform!
kolom_z = [f'Z{i+1}' for i in range(n_komponen_pilihan)]
print(pd.DataFrame(Z_baru, columns=kolom_z, index=data_baru.index).round(4))

# STEP 3: Prediksi
print("\n" + "-" * 50)
print("STEP 3: Masukkan Z ke model regresi PCA -> prediksi!")
print("-" * 50)
prediksi_pca = model_pca.predict(Z_baru)

print(f"\n{'Mahasiswa':<15} {'Regresi Biasa':>15} {'Regresi PCA':>15}")
print("-" * 47)
for i, nama in enumerate(data_baru.index):
    print(f"{nama:<15} {prediksi_biasa[i]:>15.2f} {prediksi_pca[i]:>15.2f}")

print("\nKedua model memberikan hasil yang cukup mirip!")


# =============================================================================
# RINGKASAN AKHIR
# =============================================================================
print("\n" + "=" * 70)
print("RINGKASAN ALUR")
print("=" * 70)
print("""
REGRESI BIASA (Tanpa PCA):
  TRAINING:  X_train -> model.fit(X_train, y) -> model
  PREDIKSI:  X_baru  -> model.predict(X_baru) -> IPK

REGRESI DENGAN PCA:
  TRAINING:
    X_train -> scaler.fit_transform() -> X_scaled
    X_scaled -> pca.fit_transform() -> Z_train
    Z_train -> model_pca.fit(Z_train, y) -> model_pca

  PREDIKSI DATA BARU:
    X_baru -> scaler.transform() -> X_baru_scaled      <-- BUKAN fit_transform!
    X_baru_scaled -> pca.transform() -> Z_baru          <-- BUKAN fit_transform!
    Z_baru -> model_pca.predict(Z_baru) -> IPK

Yang HARUS diingat:
  1. fit_transform() HANYA untuk data training
  2. transform() untuk data testing dan data baru
  3. Scaler dan PCA harus DISIMPAN (jangan di-fit ulang!)
""")

print("Tutorial selesai!")
