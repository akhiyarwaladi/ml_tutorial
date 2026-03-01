"""
Pertemuan 1: Customer Segmentation dengan K-Means Clustering
Mengelompokkan Wisatawan Indonesia untuk Strategi Marketing

Converted from Jupyter notebook to standalone Python script.
"""

# === Agg backend MUST be set before any other matplotlib imports ===
import matplotlib
matplotlib.use('Agg')

import os
os.chdir(r'C:\Users\MyPC PRO\Documents\ml_tutorial')

# Create output directory if it doesn't exist
os.makedirs('output', exist_ok=True)

# =============================================
# 1. Setup & Import Library
# =============================================
import pandas as pd                                    # Untuk baca & olah data tabel
import numpy as np                                     # Untuk operasi matematika
import matplotlib.pyplot as plt                        # Untuk membuat grafik
import seaborn as sns                                  # Untuk grafik yang lebih bagus
from sklearn.preprocessing import StandardScaler       # Untuk normalisasi data
from sklearn.cluster import KMeans                     # Algoritma K-Means
from math import pi
import warnings
warnings.filterwarnings('ignore')                      # Sembunyikan warning

# Atur style grafik agar lebih rapi
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 12

print('Semua library berhasil di-import!')

# =============================================
# 2. Muat Dataset (dari file lokal)
# =============================================
DATA_DIR = 'datasets/indonesia-tourism-destination'

# Data tempat wisata
df_wisata = pd.read_csv(f'{DATA_DIR}/tourism_with_id.csv')

# Data rating user terhadap tempat wisata
df_rating = pd.read_csv(f'{DATA_DIR}/tourism_rating.csv')

# Data profil user
df_user = pd.read_csv(f'{DATA_DIR}/user.csv')

print(f'Data Wisata  : {df_wisata.shape[0]} baris, {df_wisata.shape[1]} kolom')
print(f'Data Rating  : {df_rating.shape[0]} baris, {df_rating.shape[1]} kolom')
print(f'Data User    : {df_user.shape[0]} baris, {df_user.shape[1]} kolom')

# =============================================
# 3. Exploratory Data Analysis (EDA)
# =============================================

# === 3.1 Mengenal Data Tempat Wisata ===

# Lihat 5 baris pertama data wisata
print('\n=== 5 DATA WISATA PERTAMA ===')
print(df_wisata.head())

# Info tentang kolom-kolom di data wisata
print('\n=== KOLOM DATA WISATA ===')
print(df_wisata.columns.tolist())
print()
print('=== TIPE DATA ===')
print(df_wisata.dtypes)

# Statistik deskriptif data wisata
print('\n=== STATISTIK DESKRIPTIF DATA WISATA ===')
print(df_wisata.describe())

# Berapa banyak kategori wisata yang ada?
print('\n=== KATEGORI WISATA ===')
print(df_wisata['Category'].value_counts())
print()

# Berapa banyak kota?
print('=== KOTA ===')
print(df_wisata['City'].value_counts())

# Visualisasi: Jumlah tempat wisata per kategori
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Chart 1: Wisata per kategori
kategori_counts = df_wisata['Category'].value_counts()
colors_cat = sns.color_palette('Set2', len(kategori_counts))
axes[0].barh(kategori_counts.index, kategori_counts.values, color=colors_cat)
axes[0].set_title('Jumlah Tempat Wisata per Kategori', fontweight='bold')
axes[0].set_xlabel('Jumlah')
for i, v in enumerate(kategori_counts.values):
    axes[0].text(v + 1, i, str(v), va='center', fontweight='bold')

# Chart 2: Wisata per kota
kota_counts = df_wisata['City'].value_counts()
colors_city = sns.color_palette('Set3', len(kota_counts))
axes[1].barh(kota_counts.index, kota_counts.values, color=colors_city)
axes[1].set_title('Jumlah Tempat Wisata per Kota', fontweight='bold')
axes[1].set_xlabel('Jumlah')
for i, v in enumerate(kota_counts.values):
    axes[1].text(v + 1, i, str(v), va='center', fontweight='bold')

plt.tight_layout()
plt.savefig('output/p1_fig1.png', dpi=100, bbox_inches='tight'); plt.close()

# === 3.2 Mengenal Data User ===

print('\n=== 5 DATA USER PERTAMA ===')
print(df_user.head())
print()

# Statistik usia user
print('=== STATISTIK USIA USER ===')
print(f"Usia termuda : {df_user['Age'].min()} tahun")
print(f"Usia tertua  : {df_user['Age'].max()} tahun")
print(f"Rata-rata    : {df_user['Age'].mean():.1f} tahun")
print(f"Jumlah user  : {df_user['User_Id'].nunique()} orang")

# Distribusi usia user
plt.figure(figsize=(10, 5))
sns.histplot(data=df_user, x='Age', bins=20, kde=True, color='steelblue')
plt.title('Distribusi Usia Wisatawan', fontweight='bold')
plt.xlabel('Usia (tahun)')
plt.ylabel('Jumlah User')
plt.axvline(df_user['Age'].mean(), color='red', linestyle='--', label=f"Rata-rata: {df_user['Age'].mean():.0f} tahun")
plt.legend()
plt.savefig('output/p1_fig2.png', dpi=100, bbox_inches='tight'); plt.close()

# === 3.3 Mengenal Data Rating ===

print('\n=== 5 DATA RATING PERTAMA ===')
print(df_rating.head())
print()

# Statistik rating
print('=== STATISTIK RATING ===')
print(f"Total rating     : {len(df_rating)} entries")
print(f"Unique user      : {df_rating['User_Id'].nunique()} orang")
print(f"Unique tempat    : {df_rating['Place_Id'].nunique()} tempat")
print(f"Rating min       : {df_rating['Place_Ratings'].min()}")
print(f"Rating max       : {df_rating['Place_Ratings'].max()}")
print(f"Rating rata-rata : {df_rating['Place_Ratings'].mean():.2f}")

# Distribusi rating
plt.figure(figsize=(8, 5))
rating_counts = df_rating['Place_Ratings'].value_counts().sort_index()
colors_rating = ['#e74c3c', '#e67e22', '#f1c40f', '#2ecc71', '#27ae60']
plt.bar(rating_counts.index, rating_counts.values, color=colors_rating, edgecolor='white', linewidth=2)
plt.title('Distribusi Rating Wisatawan', fontweight='bold')
plt.xlabel('Rating')
plt.ylabel('Jumlah')
plt.xticks(rating_counts.index)
for i, v in enumerate(rating_counts.values):
    plt.text(rating_counts.index[i], v + 20, str(v), ha='center', fontweight='bold')
plt.savefig('output/p1_fig3.png', dpi=100, bbox_inches='tight'); plt.close()

# =============================================
# 4. Feature Engineering: Membuat Profil User
# =============================================

# STEP 1: Gabungkan data rating dengan data wisata
df_merged = df_rating.merge(df_wisata[['Place_Id', 'Category', 'City', 'Price']],
                            on='Place_Id',
                            how='left')

print('\nData setelah digabung:')
print(df_merged.head())

# STEP 2: Hitung fitur-fitur untuk setiap user
user_features = df_merged.groupby('User_Id').agg(
    jumlah_kunjungan = ('Place_Id', 'count'),                # Berapa tempat yang dikunjungi
    rata_rata_rating = ('Place_Ratings', 'mean'),             # Rata-rata rating yang diberikan
    rata_rata_harga  = ('Price', 'mean'),                     # Rata-rata harga tempat
    jumlah_kategori  = ('Category', 'nunique'),               # Berapa kategori berbeda
    jumlah_kota      = ('City', 'nunique'),                   # Berapa kota berbeda
).reset_index()

print(f'\nProfil user berhasil dibuat untuk {len(user_features)} user')
print(user_features.head())

# STEP 3: Tambahkan data usia dari tabel user
df_profil = user_features.merge(df_user[['User_Id', 'Age']], on='User_Id', how='left')

# Rename kolom Age menjadi usia
df_profil = df_profil.rename(columns={'Age': 'usia'})

print('\n=== PROFIL LENGKAP USER ===')
print(f'Jumlah user: {len(df_profil)}')
print()
print(df_profil.head(10))

# Statistik deskriptif profil user
print('\n=== STATISTIK DESKRIPTIF PROFIL USER ===')
print(df_profil.describe().round(2))

# Cek apakah ada data kosong (missing values)
print('\n=== MISSING VALUES ===')
print(df_profil.isnull().sum())
print()

# Jika ada missing values, isi dengan rata-rata (median)
df_profil = df_profil.fillna(df_profil.median(numeric_only=True))
print('Missing values sudah ditangani!')

# Visualisasi distribusi setiap fitur user
fitur_list = ['usia', 'jumlah_kunjungan', 'rata_rata_rating',
              'rata_rata_harga', 'jumlah_kategori', 'jumlah_kota']

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
colors = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12', '#9b59b6', '#1abc9c']

for i, (fitur, color) in enumerate(zip(fitur_list, colors)):
    row = i // 3
    col = i % 3
    sns.histplot(data=df_profil, x=fitur, bins=15, kde=True, ax=axes[row][col], color=color)
    axes[row][col].set_title(f'Distribusi: {fitur}', fontweight='bold')

plt.suptitle('Distribusi Fitur Profil User', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('output/p1_fig4.png', dpi=100, bbox_inches='tight'); plt.close()

# =============================================
# 5. Normalisasi Data (Preprocessing)
# =============================================

# Pilih kolom fitur untuk clustering (tanpa User_Id)
fitur_untuk_cluster = ['usia', 'jumlah_kunjungan', 'rata_rata_rating',
                       'rata_rata_harga', 'jumlah_kategori', 'jumlah_kota']

X = df_profil[fitur_untuk_cluster].copy()

# Normalisasi dengan StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Lihat hasilnya
X_scaled_df = pd.DataFrame(X_scaled, columns=fitur_untuk_cluster)
print('\n=== DATA SEBELUM NORMALISASI (5 baris pertama) ===')
print(X.head().to_string())
print()
print('=== DATA SETELAH NORMALISASI (5 baris pertama) ===')
print(X_scaled_df.head().round(2).to_string())
print()
print('Sekarang semua fitur punya skala yang setara!')

# =============================================
# 6. Menentukan Jumlah Cluster Optimal: Elbow Method
# =============================================

# Elbow Method: coba K dari 2 sampai 10
inertias = []    # List untuk menyimpan nilai inertia
K_range = range(2, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertias.append(kmeans.inertia_)
    print(f'K = {k}  |  Inertia = {kmeans.inertia_:.2f}')

# Plot Elbow
plt.figure(figsize=(10, 6))
plt.plot(K_range, inertias, 'bo-', linewidth=2, markersize=10)
plt.title('Elbow Method: Menentukan Jumlah Cluster Optimal', fontweight='bold', fontsize=14)
plt.xlabel('Jumlah Cluster (K)', fontsize=12)
plt.ylabel('Inertia (Total Jarak Dalam Cluster)', fontsize=12)
plt.xticks(K_range)
plt.grid(True, alpha=0.3)

# Tandai elbow point (biasanya K=3 atau K=4)
plt.annotate('Elbow Point?', xy=(4, inertias[2]), fontsize=12, fontweight='bold',
             color='red', arrowprops=dict(arrowstyle='->', color='red'),
             xytext=(6, inertias[1]))
plt.savefig('output/p1_fig5.png', dpi=100, bbox_inches='tight'); plt.close()

print('\nPilih K di titik dimana grafik mulai melandai (bentuk siku)!')

# =============================================
# 7. Jalankan K-Means Clustering!
# =============================================

# Ubah angka ini jika ingin mencoba jumlah cluster berbeda
N_CLUSTERS = 4

# Buat dan jalankan model K-Means
kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=10)
df_profil['cluster'] = kmeans.fit_predict(X_scaled)

# Lihat hasil: setiap user sekarang punya label cluster!
print(f'\nClustering selesai! {N_CLUSTERS} cluster terbentuk.\n')
print('=== JUMLAH USER PER CLUSTER ===')
print(df_profil['cluster'].value_counts().sort_index())
print()
print('=== CONTOH DATA DENGAN LABEL CLUSTER ===')
print(df_profil.head(10))

# =============================================
# 8. Visualisasi Hasil Clustering
# =============================================

# Visualisasi 1: Scatter plot - Usia vs Rata-rata Harga
plt.figure(figsize=(12, 7))
scatter = plt.scatter(df_profil['usia'],
                      df_profil['rata_rata_harga'],
                      c=df_profil['cluster'],
                      cmap='Set1',
                      s=80,
                      alpha=0.7,
                      edgecolors='white',
                      linewidth=0.5)

plt.colorbar(scatter, label='Cluster')
plt.title('Segmentasi Wisatawan: Usia vs Budget', fontweight='bold', fontsize=14)
plt.xlabel('Usia (tahun)', fontsize=12)
plt.ylabel('Rata-rata Harga Tempat yang Dikunjungi (Rp)', fontsize=12)
plt.grid(True, alpha=0.3)
plt.savefig('output/p1_fig6.png', dpi=100, bbox_inches='tight'); plt.close()

# Visualisasi 2: Scatter plot - Jumlah Kunjungan vs Jumlah Kategori
plt.figure(figsize=(12, 7))
scatter = plt.scatter(df_profil['jumlah_kunjungan'],
                      df_profil['jumlah_kategori'],
                      c=df_profil['cluster'],
                      cmap='Set1',
                      s=80,
                      alpha=0.7,
                      edgecolors='white',
                      linewidth=0.5)

plt.colorbar(scatter, label='Cluster')
plt.title('Segmentasi Wisatawan: Aktivitas vs Variasi Minat', fontweight='bold', fontsize=14)
plt.xlabel('Jumlah Tempat Dikunjungi', fontsize=12)
plt.ylabel('Jumlah Kategori Wisata Berbeda', fontsize=12)
plt.grid(True, alpha=0.3)
plt.savefig('output/p1_fig7.png', dpi=100, bbox_inches='tight'); plt.close()

# Visualisasi 3: Pie chart proporsi user per cluster
cluster_sizes = df_profil['cluster'].value_counts().sort_index()

plt.figure(figsize=(8, 8))
colors_pie = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6']
labels = [f'Cluster {i}\n({v} user)' for i, v in zip(cluster_sizes.index, cluster_sizes.values)]

plt.pie(cluster_sizes.values,
        labels=labels,
        colors=colors_pie[:N_CLUSTERS],
        autopct='%1.1f%%',
        startangle=140,
        textprops={'fontsize': 12},
        wedgeprops={'edgecolor': 'white', 'linewidth': 2})

plt.title('Proporsi User per Cluster', fontweight='bold', fontsize=14)
plt.savefig('output/p1_fig8.png', dpi=100, bbox_inches='tight'); plt.close()

# =============================================
# 9. Analisis Profil Setiap Cluster
# =============================================

# Hitung rata-rata setiap fitur per cluster
profil_cluster = df_profil.groupby('cluster')[fitur_untuk_cluster].mean().round(2)

print('\n' + '=' * 70)
print('PROFIL RATA-RATA SETIAP CLUSTER')
print('=' * 70)
print(profil_cluster)

# Visualisasi profil cluster dengan heatmap
# Normalisasi per kolom agar bisa dibandingkan apple-to-apple
profil_normalized = profil_cluster.copy()
for col in profil_normalized.columns:
    col_min = profil_normalized[col].min()
    col_max = profil_normalized[col].max()
    if col_max > col_min:
        profil_normalized[col] = (profil_normalized[col] - col_min) / (col_max - col_min)
    else:
        profil_normalized[col] = 0.5

plt.figure(figsize=(12, 5))
sns.heatmap(profil_normalized,
            annot=profil_cluster.values,  # Tampilkan angka asli
            fmt='.1f',
            cmap='YlOrRd',
            linewidths=2,
            linecolor='white',
            xticklabels=fitur_untuk_cluster,
            yticklabels=[f'Cluster {i}' for i in range(N_CLUSTERS)])

plt.title('Heatmap Profil Cluster (warna lebih gelap = nilai lebih tinggi)', fontweight='bold', fontsize=13)
plt.xlabel('')
plt.ylabel('')
plt.tight_layout()
plt.savefig('output/p1_fig9.png', dpi=100, bbox_inches='tight'); plt.close()

# Radar Chart / Spider Chart untuk setiap cluster
categories_radar = fitur_untuk_cluster
N_features = len(categories_radar)

# Buat sudut untuk setiap fitur
angles = [n / float(N_features) * 2 * pi for n in range(N_features)]
angles += angles[:1]  # Tutup lingkaran

fig, axes = plt.subplots(1, N_CLUSTERS, figsize=(5 * N_CLUSTERS, 5),
                         subplot_kw=dict(polar=True))

colors_radar = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12']

for idx in range(N_CLUSTERS):
    ax = axes[idx] if N_CLUSTERS > 1 else axes
    values = profil_normalized.iloc[idx].values.tolist()
    values += values[:1]  # Tutup lingkaran

    ax.plot(angles, values, 'o-', linewidth=2, color=colors_radar[idx])
    ax.fill(angles, values, alpha=0.25, color=colors_radar[idx])
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories_radar, size=8)
    ax.set_ylim(0, 1)
    ax.set_title(f'Cluster {idx}', fontweight='bold', fontsize=13, pad=15)

plt.suptitle('Radar Chart: Profil Setiap Cluster Wisatawan',
             fontsize=15, fontweight='bold', y=1.05)
plt.tight_layout()
plt.savefig('output/p1_fig10.png', dpi=100, bbox_inches='tight'); plt.close()

# Boxplot perbandingan antar cluster untuk setiap fitur
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
colors_box = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12']

for i, fitur in enumerate(fitur_untuk_cluster):
    row = i // 3
    col = i % 3
    bp = df_profil.boxplot(column=fitur, by='cluster', ax=axes[row][col],
                           patch_artist=True, return_type='dict')

    # Warnai setiap box
    for j, box in enumerate(bp[fitur]['boxes']):
        box.set_facecolor(colors_box[j % len(colors_box)])
        box.set_alpha(0.7)

    axes[row][col].set_title(f'{fitur}', fontweight='bold', fontsize=12)
    axes[row][col].set_xlabel('Cluster')

plt.suptitle('Perbandingan Fitur Antar Cluster', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('output/p1_fig11.png', dpi=100, bbox_inches='tight'); plt.close()

# =============================================
# 10. Interpretasi Bisnis: Memberi Nama Segmen
# =============================================

print('\n' + '=' * 70)
print('INTERPRETASI SEGMEN WISATAWAN INDONESIA')
print('=' * 70)

for cluster_id in range(N_CLUSTERS):
    data = profil_cluster.loc[cluster_id]
    count = (df_profil['cluster'] == cluster_id).sum()
    pct = count / len(df_profil) * 100

    print(f'\n{"=" * 50}')
    print(f'CLUSTER {cluster_id} ({count} user, {pct:.1f}%)')
    print(f'{"=" * 50}')
    print(f'  Usia rata-rata          : {data["usia"]:.0f} tahun')
    print(f'  Jumlah kunjungan        : {data["jumlah_kunjungan"]:.1f} tempat')
    print(f'  Rating rata-rata        : {data["rata_rata_rating"]:.2f} / 5')
    print(f'  Budget rata-rata        : Rp {data["rata_rata_harga"]:,.0f}')
    print(f'  Variasi kategori        : {data["jumlah_kategori"]:.1f} kategori')
    print(f'  Jumlah kota             : {data["jumlah_kota"]:.1f} kota')

    # Auto-labeling berdasarkan karakteristik
    labels = []
    median_harga = profil_cluster['rata_rata_harga'].median()
    median_kunjungan = profil_cluster['jumlah_kunjungan'].median()
    median_kategori = profil_cluster['jumlah_kategori'].median()
    median_usia = profil_cluster['usia'].median()

    if data['rata_rata_harga'] > median_harga:
        labels.append('High Budget')
    else:
        labels.append('Low Budget')

    if data['jumlah_kunjungan'] > median_kunjungan:
        labels.append('Aktif')
    else:
        labels.append('Pasif')

    if data['jumlah_kategori'] > median_kategori:
        labels.append('Eksploratif')
    else:
        labels.append('Fokus')

    if data['usia'] > median_usia:
        labels.append('Senior')
    else:
        labels.append('Muda')

    print(f'  --> Karakteristik       : {", ".join(labels)}')

# =============================================
# 11. Rekomendasi Strategi Marketing per Segmen
# =============================================

print('\n' + '=' * 70)
print('REKOMENDASI STRATEGI MARKETING UNTUK TIM TRAVELOKA')
print('=' * 70)

for cluster_id in range(N_CLUSTERS):
    data = profil_cluster.loc[cluster_id]
    count = (df_profil['cluster'] == cluster_id).sum()
    pct = count / len(df_profil) * 100

    median_harga = profil_cluster['rata_rata_harga'].median()
    median_kunjungan = profil_cluster['jumlah_kunjungan'].median()
    median_usia = profil_cluster['usia'].median()
    median_kategori = profil_cluster['jumlah_kategori'].median()

    print(f'\n{"#" * 50}')
    print(f'  CLUSTER {cluster_id} ({count} user, {pct:.1f}%)')
    print(f'{"#" * 50}')

    # Strategi berdasarkan budget
    if data['rata_rata_harga'] > median_harga:
        print('  [BUDGET]    High Spender')
        print('  -> Tawarkan paket PREMIUM & destinasi eksklusif')
        print('  -> Loyalty program dengan reward tier tinggi')
    else:
        print('  [BUDGET]    Budget Traveler')
        print('  -> Tawarkan FLASH SALE & promo early bird')
        print('  -> Paket wisata hemat (bundle tiket + penginapan)')

    # Strategi berdasarkan aktivitas
    if data['jumlah_kunjungan'] > median_kunjungan:
        print('  [AKTIVITAS] Power User - sangat aktif')
        print('  -> Program referral: ajak teman dapat diskon')
        print('  -> Jadikan brand ambassador / micro-influencer')
    else:
        print('  [AKTIVITAS] Casual User - jarang aktif')
        print('  -> Kirim push notification destinasi populer')
        print('  -> Promo "Sudah lama tidak liburan? Yuk jalan lagi!"')

    # Strategi berdasarkan variasi minat
    if data['jumlah_kategori'] > median_kategori:
        print('  [MINAT]     Eksploratif - suka coba hal baru')
        print('  -> Rekomendasi kategori wisata yang belum pernah dicoba')
        print('  -> "Hidden Gems" & destinasi off-the-beaten-path')
    else:
        print('  [MINAT]     Spesialis - punya preferensi jelas')
        print('  -> Deepening: rekomendasi lebih banyak di kategori favorit')
        print('  -> Event/festival yang sesuai minat spesifik mereka')

    # Strategi berdasarkan usia
    if data['usia'] <= 25:
        print('  [CHANNEL]   Gen Z - target via TikTok & Instagram Reels')
    elif data['usia'] <= 35:
        print('  [CHANNEL]   Millennial - target via Instagram & app notif')
    else:
        print('  [CHANNEL]   Senior - target via Facebook & WhatsApp')

# =============================================
# 12. Prediksi Cluster untuk User Baru
# =============================================

def prediksi_segmen(usia, jumlah_kunjungan, rata_rata_rating,
                    rata_rata_harga, jumlah_kategori, jumlah_kota):
    """
    Fungsi untuk memprediksi segmen wisatawan baru.

    Parameter:
    - usia: umur user (tahun)
    - jumlah_kunjungan: berapa tempat yang sudah dikunjungi
    - rata_rata_rating: rata-rata rating yang diberikan (1-5)
    - rata_rata_harga: rata-rata harga tempat yang dikunjungi (Rp)
    - jumlah_kategori: berapa kategori wisata berbeda
    - jumlah_kota: berapa kota berbeda
    """
    # Buat data dalam format yang sama dengan training data
    user_baru = np.array([[usia, jumlah_kunjungan, rata_rata_rating,
                           rata_rata_harga, jumlah_kategori, jumlah_kota]])

    # Normalisasi dengan scaler yang sama
    user_scaled = scaler.transform(user_baru)

    # Prediksi cluster
    cluster = kmeans.predict(user_scaled)[0]

    return cluster


# ----- CONTOH 1: Mahasiswa backpacker -----
cluster_1 = prediksi_segmen(
    usia=22,
    jumlah_kunjungan=3,
    rata_rata_rating=4.0,
    rata_rata_harga=15000,
    jumlah_kategori=2,
    jumlah_kota=1
)
print(f'\nMahasiswa 22 tahun, budget hemat     -> Cluster {cluster_1}')

# ----- CONTOH 2: Profesional muda -----
cluster_2 = prediksi_segmen(
    usia=30,
    jumlah_kunjungan=15,
    rata_rata_rating=3.5,
    rata_rata_harga=75000,
    jumlah_kategori=5,
    jumlah_kota=4
)
print(f'Profesional 30 tahun, sering jalan    -> Cluster {cluster_2}')

# ----- CONTOH 3: Keluarga senior -----
cluster_3 = prediksi_segmen(
    usia=45,
    jumlah_kunjungan=8,
    rata_rata_rating=4.5,
    rata_rata_harga=100000,
    jumlah_kategori=3,
    jumlah_kota=2
)
print(f'Keluarga 45 tahun, wisata premium     -> Cluster {cluster_3}')

# ==============================================
# COBA SENDIRI! Ubah nilai di bawah ini
# ==============================================

# Masukkan profil kamu sendiri sebagai wisatawan:
USIA_KAMU            = 21     # Berapa umur kamu?
KUNJUNGAN_KAMU       = 5      # Berapa tempat wisata yang pernah kamu kunjungi?
RATING_KAMU          = 4.0    # Rata-rata rating yang kamu berikan (1-5)
BUDGET_KAMU          = 25000  # Rata-rata harga tempat wisata yang kamu kunjungi (Rp)
KATEGORI_KAMU        = 3      # Berapa kategori wisata berbeda? (alam, budaya, kuliner, dll)
KOTA_KAMU            = 2      # Berapa kota wisata yang pernah kamu kunjungi?

# Prediksi!
cluster_kamu = prediksi_segmen(
    USIA_KAMU, KUNJUNGAN_KAMU, RATING_KAMU,
    BUDGET_KAMU, KATEGORI_KAMU, KOTA_KAMU
)

print(f'\nKamu masuk ke CLUSTER {cluster_kamu}!')
print(f'\nProfil cluster kamu:')
print(profil_cluster.loc[cluster_kamu].to_string())

# =============================================
# 13. Visualisasi Final: Dashboard Ringkasan
# =============================================

fig = plt.figure(figsize=(20, 14))
fig.suptitle('Dashboard Segmentasi Wisatawan Indonesia',
             fontsize=20, fontweight='bold', y=0.98)

colors_dash = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12']

# --- Plot 1: Scatter Usia vs Harga ---
ax1 = fig.add_subplot(2, 2, 1)
for c in range(N_CLUSTERS):
    mask = df_profil['cluster'] == c
    ax1.scatter(df_profil.loc[mask, 'usia'],
                df_profil.loc[mask, 'rata_rata_harga'],
                c=colors_dash[c], label=f'Cluster {c}',
                s=60, alpha=0.6, edgecolors='white')
ax1.set_title('Usia vs Budget Wisata', fontweight='bold')
ax1.set_xlabel('Usia')
ax1.set_ylabel('Rata-rata Harga (Rp)')
ax1.legend()
ax1.grid(True, alpha=0.3)

# --- Plot 2: Scatter Kunjungan vs Rating ---
ax2 = fig.add_subplot(2, 2, 2)
for c in range(N_CLUSTERS):
    mask = df_profil['cluster'] == c
    ax2.scatter(df_profil.loc[mask, 'jumlah_kunjungan'],
                df_profil.loc[mask, 'rata_rata_rating'],
                c=colors_dash[c], label=f'Cluster {c}',
                s=60, alpha=0.6, edgecolors='white')
ax2.set_title('Aktivitas vs Kepuasan', fontweight='bold')
ax2.set_xlabel('Jumlah Kunjungan')
ax2.set_ylabel('Rata-rata Rating')
ax2.legend()
ax2.grid(True, alpha=0.3)

# --- Plot 3: Bar chart rata-rata budget per cluster ---
ax3 = fig.add_subplot(2, 2, 3)
budget_per_cluster = df_profil.groupby('cluster')['rata_rata_harga'].mean()
bars = ax3.bar(budget_per_cluster.index, budget_per_cluster.values,
               color=colors_dash[:N_CLUSTERS], edgecolor='white', linewidth=2)
ax3.set_title('Rata-rata Budget per Cluster', fontweight='bold')
ax3.set_xlabel('Cluster')
ax3.set_ylabel('Rata-rata Harga (Rp)')
for bar in bars:
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2., height,
             f'Rp {height:,.0f}', ha='center', va='bottom', fontweight='bold')

# --- Plot 4: Bar chart rata-rata kunjungan per cluster ---
ax4 = fig.add_subplot(2, 2, 4)
visit_per_cluster = df_profil.groupby('cluster')['jumlah_kunjungan'].mean()
bars = ax4.bar(visit_per_cluster.index, visit_per_cluster.values,
               color=colors_dash[:N_CLUSTERS], edgecolor='white', linewidth=2)
ax4.set_title('Rata-rata Kunjungan per Cluster', fontweight='bold')
ax4.set_xlabel('Cluster')
ax4.set_ylabel('Jumlah Kunjungan')
for bar in bars:
    height = bar.get_height()
    ax4.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.1f}', ha='center', va='bottom', fontweight='bold')

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig('output/p1_fig12.png', dpi=100, bbox_inches='tight'); plt.close()

# =============================================
# Done!
# =============================================
print('\n' + '=' * 70)
print('SELESAI! Semua figure tersimpan di folder output/')
print('=' * 70)
print('Files yang dihasilkan:')
for i in range(1, 13):
    fname = f'output/p1_fig{i}.png'
    if os.path.exists(fname):
        print(f'  [OK] {fname}')
    else:
        print(f'  [--] {fname} (tidak ditemukan)')
