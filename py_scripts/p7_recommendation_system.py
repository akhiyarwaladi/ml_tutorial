import matplotlib
matplotlib.use('Agg')

import os
os.chdir(r'C:\Users\MyPC PRO\Documents\ml_tutorial')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings('ignore')

sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 12

print('Library berhasil di-import!')

# ---
# 2. Load Dataset Wisata Indonesia
# ---

DATA_DIR = 'datasets/indonesia-tourism-destination'

df_wisata = pd.read_csv(f'{DATA_DIR}/tourism_with_id.csv')
df_rating = pd.read_csv(f'{DATA_DIR}/tourism_rating.csv')
df_user = pd.read_csv(f'{DATA_DIR}/user.csv')

print(f'Data Wisata  : {df_wisata.shape[0]} tempat, {df_wisata.shape[1]} kolom')
print(f'Data Rating  : {df_rating.shape[0]} rating')
print(f'Data User    : {df_user.shape[0]} user')
print(f'\nKolom Wisata : {df_wisata.columns.tolist()}')

print(df_wisata.head())

# ---
# 3. EDA: Mengenal Destinasi Wisata Indonesia
# ---

# Statistik dataset
print('=== STATISTIK WISATA ===')
print(f"Jumlah destinasi  : {df_wisata['Place_Id'].nunique()}")
print(f"Jumlah kota       : {df_wisata['City'].nunique()}")
print(f"Jumlah kategori   : {df_wisata['Category'].nunique()}")
print(f"Range harga       : Rp {df_wisata['Price'].min():,.0f} - Rp {df_wisata['Price'].max():,.0f}")
print(f"Rating rata-rata  : {df_wisata['Rating'].mean():.2f}")

# Visualisasi
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Per kategori
cat_counts = df_wisata['Category'].value_counts()
axes[0].barh(cat_counts.index, cat_counts.values, color=sns.color_palette('Set2', len(cat_counts)))
axes[0].set_title('Wisata per Kategori', fontweight='bold')
for i, v in enumerate(cat_counts.values):
    axes[0].text(v + 1, i, str(v), va='center', fontweight='bold')

# Per kota
city_counts = df_wisata['City'].value_counts()
axes[1].barh(city_counts.index, city_counts.values, color=sns.color_palette('Set3', len(city_counts)))
axes[1].set_title('Wisata per Kota', fontweight='bold')
for i, v in enumerate(city_counts.values):
    axes[1].text(v + 1, i, str(v), va='center', fontweight='bold')

# Distribusi rating
axes[2].hist(df_wisata['Rating'], bins=10, color='steelblue', edgecolor='white')
axes[2].set_title('Distribusi Rating', fontweight='bold')
axes[2].set_xlabel('Rating')
axes[2].axvline(df_wisata['Rating'].mean(), color='red', linestyle='--',
                label=f"Mean: {df_wisata['Rating'].mean():.2f}")
axes[2].legend()

plt.tight_layout()
plt.savefig('output/p7_fig1.png', dpi=100, bbox_inches='tight'); plt.close()

# ---
# 4. Content-Based Filtering
# ---

# =============================================
# CONTENT-BASED: FITUR NUMERIK + KATEGORIKAL
# =============================================

# One-hot encoding untuk Category dan City
df_features = pd.get_dummies(df_wisata[['Category', 'City']], prefix=['cat', 'city'])

# Normalisasi Price dan Rating (0-1)
scaler = MinMaxScaler()
df_features['price_norm'] = scaler.fit_transform(df_wisata[['Price']])
df_features['rating_norm'] = scaler.fit_transform(df_wisata[['Rating']])

print(f'Feature matrix: {df_features.shape[0]} tempat x {df_features.shape[1]} fitur')
print(f'Fitur: {df_features.columns.tolist()[:10]}...')
print(df_features.head())

# Hitung Cosine Similarity antar semua tempat wisata
cosine_sim = cosine_similarity(df_features)

print(f'Similarity matrix: {cosine_sim.shape}')
print(f'Nilai berkisar: {cosine_sim.min():.3f} - {cosine_sim.max():.3f}')

# Visualisasi sample similarity matrix
sample_n = 15
sample_names = df_wisata['Place_Name'].iloc[:sample_n].tolist()

plt.figure(figsize=(12, 10))
sns.heatmap(cosine_sim[:sample_n, :sample_n],
            xticklabels=sample_names, yticklabels=sample_names,
            cmap='YlOrRd', annot=True, fmt='.2f',
            linewidths=0.5, linecolor='white')
plt.title('Cosine Similarity Matrix (Sample 15 Tempat)',
          fontweight='bold', fontsize=13)
plt.xticks(rotation=45, ha='right', fontsize=9)
plt.yticks(fontsize=9)
plt.tight_layout()
plt.savefig('output/p7_fig2.png', dpi=100, bbox_inches='tight'); plt.close()

print('Warna lebih gelap = lebih mirip. Diagonal = 1.00 (mirip dengan diri sendiri)')

# =============================================
# FUNGSI REKOMENDASI CONTENT-BASED
# =============================================

def rekomendasi_content_based(nama_tempat, top_n=5):
    """
    Rekomendasikan tempat wisata yang mirip berdasarkan fitur.

    Parameter:
    - nama_tempat: nama tempat wisata yang disukai user
    - top_n: jumlah rekomendasi
    """
    # Cari index tempat
    matches = df_wisata[df_wisata['Place_Name'].str.contains(nama_tempat, case=False, na=False)]

    if len(matches) == 0:
        print(f'Tempat "{nama_tempat}" tidak ditemukan!')
        print(f'Coba: {df_wisata["Place_Name"].sample(5).tolist()}')
        return None

    idx = matches.index[0]
    tempat_asli = df_wisata.iloc[idx]

    # Ambil similarity score untuk tempat ini
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    # Ambil top N (skip index 0 karena itu diri sendiri)
    top_indices = [i[0] for i in sim_scores[1:top_n+1]]
    top_scores = [i[1] for i in sim_scores[1:top_n+1]]

    # Buat dataframe rekomendasi
    rekomendasi = df_wisata.iloc[top_indices][['Place_Name', 'Category', 'City',
                                               'Rating', 'Price']].copy()
    rekomendasi['Similarity'] = [f'{s:.3f}' for s in top_scores]
    rekomendasi = rekomendasi.reset_index(drop=True)
    rekomendasi.index = rekomendasi.index + 1  # Mulai dari 1

    print(f'\n{"=" * 60}')
    print(f'  Kamu menyukai: {tempat_asli["Place_Name"]}')
    print(f'  Kategori     : {tempat_asli["Category"]}')
    print(f'  Kota         : {tempat_asli["City"]}')
    print(f'  Rating       : {tempat_asli["Rating"]}')
    print(f'{"=" * 60}')
    print(f'\n  TOP {top_n} REKOMENDASI UNTUK KAMU:')
    print(f'{"=" * 60}')

    return rekomendasi


# Test!
print('=== CONTOH REKOMENDASI ====')
# Coba dengan beberapa tempat
sample_places = df_wisata['Place_Name'].sample(3, random_state=42).tolist()
result = rekomendasi_content_based(sample_places[0], top_n=5)
if result is not None:
    print(result)

# Rekomendasi untuk beberapa destinasi populer
test_places = df_wisata.nlargest(3, 'Rating')['Place_Name'].tolist()

for place in test_places:
    result = rekomendasi_content_based(place, top_n=3)
    if result is not None:
        print(result.to_string())
        print()

# ---
# 5. Collaborative Filtering
# ---

# Buat User-Item Matrix
user_item = df_rating.pivot_table(
    index='User_Id',
    columns='Place_Id',
    values='Place_Ratings',
    fill_value=0
)

print(f'User-Item Matrix: {user_item.shape[0]} user x {user_item.shape[1]} tempat')
print(f'Sparsity: {(user_item == 0).sum().sum() / (user_item.shape[0] * user_item.shape[1]) * 100:.1f}%')
print(f'(Artinya {(user_item == 0).sum().sum() / (user_item.shape[0] * user_item.shape[1]) * 100:.1f}% pasangan user-tempat belum ada ratingnya)')

# Visualisasi sample
sample_matrix = user_item.iloc[:15, :15]
plt.figure(figsize=(12, 8))
sns.heatmap(sample_matrix, cmap='YlOrRd', annot=True, fmt='.0f',
            linewidths=0.5, linecolor='white')
plt.title('User-Item Rating Matrix (Sample 15x15)', fontweight='bold', fontsize=13)
plt.xlabel('Place ID')
plt.ylabel('User ID')
plt.tight_layout()
plt.savefig('output/p7_fig3.png', dpi=100, bbox_inches='tight'); plt.close()

print('0 = belum pernah dikunjungi/rating. Tugas kita: prediksi angka-angka 0 ini!')

# Hitung Cosine Similarity antar user
user_sim = cosine_similarity(user_item)
user_sim_df = pd.DataFrame(user_sim, index=user_item.index, columns=user_item.index)

print(f'User Similarity Matrix: {user_sim_df.shape}')

# Visualisasi
plt.figure(figsize=(10, 8))
sns.heatmap(user_sim_df.iloc[:20, :20], cmap='coolwarm', center=0.5,
            linewidths=0.5, linecolor='white')
plt.title('User Similarity Matrix (Top 20 Users)', fontweight='bold', fontsize=13)
plt.tight_layout()
plt.savefig('output/p7_fig4.png', dpi=100, bbox_inches='tight'); plt.close()

# =============================================
# FUNGSI REKOMENDASI COLLABORATIVE FILTERING
# =============================================

def rekomendasi_collaborative(user_id, top_n=5):
    """
    Rekomendasikan tempat wisata berdasarkan user yang serupa.

    Parameter:
    - user_id: ID user yang ingin diberi rekomendasi
    - top_n: jumlah rekomendasi
    """
    if user_id not in user_item.index:
        print(f'User {user_id} tidak ditemukan!')
        print(f'User tersedia: {user_item.index[:10].tolist()}...')
        return None

    # 1. Cari user-user yang paling mirip
    similar_users = user_sim_df[user_id].sort_values(ascending=False)
    similar_users = similar_users.drop(user_id)  # Hapus diri sendiri
    top_similar = similar_users.head(10)  # Top 10 user mirip

    # 2. Tempat yang sudah dikunjungi user ini
    visited = user_item.loc[user_id]
    visited_places = visited[visited > 0].index.tolist()

    # 3. Prediksi rating untuk tempat yang BELUM dikunjungi
    unvisited = visited[visited == 0].index.tolist()

    predictions = {}
    for place_id in unvisited:
        # Weighted average rating dari user-user mirip
        numerator = 0
        denominator = 0
        for similar_user_id, similarity in top_similar.items():
            if user_item.loc[similar_user_id, place_id] > 0:
                rating = user_item.loc[similar_user_id, place_id]
                numerator += similarity * rating
                denominator += abs(similarity)

        if denominator > 0:
            predictions[place_id] = numerator / denominator

    # 4. Sort dan ambil top N
    sorted_preds = sorted(predictions.items(), key=lambda x: x[1], reverse=True)[:top_n]

    # 5. Buat output
    print(f'\n{"=" * 60}')
    print(f'  Rekomendasi untuk User {user_id}')
    print(f'  Sudah mengunjungi {len(visited_places)} tempat')
    print(f'  Top 3 user mirip: {top_similar.head(3).index.tolist()}')
    print(f'{"=" * 60}')

    if not sorted_preds:
        print('  Tidak ada rekomendasi (data rating terlalu sedikit)')
        return None

    rec_ids = [p[0] for p in sorted_preds]
    rec_scores = [p[1] for p in sorted_preds]

    rekomendasi = df_wisata[df_wisata['Place_Id'].isin(rec_ids)][
        ['Place_Name', 'Category', 'City', 'Rating', 'Price']].copy()
    rekomendasi['Predicted_Rating'] = [f'{s:.2f}' for s in rec_scores[:len(rekomendasi)]]
    rekomendasi = rekomendasi.reset_index(drop=True)
    rekomendasi.index = rekomendasi.index + 1

    return rekomendasi


# Test!
sample_user = user_item.index[0]
result = rekomendasi_collaborative(sample_user, top_n=5)
if result is not None:
    print(result.to_string())

# Test dengan beberapa user
test_users = user_item.index[:3].tolist()

for uid in test_users:
    result = rekomendasi_collaborative(uid, top_n=3)
    if result is not None:
        print(result.to_string())
        print()

# ---
# 6. Hybrid Recommendation: Gabungan Keduanya
# ---

# =============================================
# HYBRID RECOMMENDATION SYSTEM
# =============================================

def rekomendasi_hybrid(user_id, nama_tempat_favorit, top_n=5):
    """
    Hybrid: gabungkan Content-Based dan Collaborative Filtering.

    Parameter:
    - user_id: ID user
    - nama_tempat_favorit: tempat yang baru saja disukai user
    - top_n: jumlah rekomendasi
    """
    print(f'\n{"#" * 60}')
    print(f'  HYBRID RECOMMENDATION')
    print(f'  User: {user_id} | Favorit: {nama_tempat_favorit}')
    print(f'{"#" * 60}')

    # Content-Based recommendations
    print(f'\n--- Content-Based (tempat mirip "{nama_tempat_favorit}") ---')
    cb_result = rekomendasi_content_based(nama_tempat_favorit, top_n=top_n)

    # Collaborative Filtering recommendations
    print(f'\n--- Collaborative (user mirip dengan User {user_id}) ---')
    cf_result = rekomendasi_collaborative(user_id, top_n=top_n)

    # Gabungkan (unique)
    all_recs = set()
    combined = []

    if cb_result is not None:
        for _, row in cb_result.iterrows():
            name = row['Place_Name']
            if name not in all_recs:
                all_recs.add(name)
                combined.append({
                    'Place_Name': name,
                    'Category': row['Category'],
                    'City': row['City'],
                    'Rating': row['Rating'],
                    'Source': 'Content-Based'
                })

    if cf_result is not None:
        for _, row in cf_result.iterrows():
            name = row['Place_Name']
            if name not in all_recs:
                all_recs.add(name)
                combined.append({
                    'Place_Name': name,
                    'Category': row['Category'],
                    'City': row['City'],
                    'Rating': row['Rating'],
                    'Source': 'Collaborative'
                })

    if combined:
        hybrid_df = pd.DataFrame(combined).head(top_n)
        hybrid_df.index = range(1, len(hybrid_df) + 1)

        print(f'\n{"=" * 60}')
        print(f'  REKOMENDASI FINAL (Hybrid)')
        print(f'{"=" * 60}')
        print(hybrid_df.to_string())
        return hybrid_df

    return None


# Test Hybrid
sample_user = user_item.index[0]
sample_place = df_wisata['Place_Name'].iloc[0]
rekomendasi_hybrid(sample_user, sample_place, top_n=5)

# ---
# 7. Visualisasi: Dashboard Rekomendasi
# ---

# =============================================
# DASHBOARD RECOMMENDATION SYSTEM
# =============================================

# Pilih user dan tempat favorit
demo_user = user_item.index[0]
demo_place_idx = 0
demo_place = df_wisata['Place_Name'].iloc[demo_place_idx]

# Content-Based: dapatkan rekomendasi
idx = demo_place_idx
sim_scores = list(enumerate(cosine_sim[idx]))
sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:6]
rec_indices = [i[0] for i in sim_scores]
rec_similarities = [i[1] for i in sim_scores]
rec_names = df_wisata.iloc[rec_indices]['Place_Name'].tolist()
rec_ratings = df_wisata.iloc[rec_indices]['Rating'].tolist()
rec_categories = df_wisata.iloc[rec_indices]['Category'].tolist()

# Visualisasi
fig = plt.figure(figsize=(18, 10))
fig.suptitle(f'Dashboard Rekomendasi: "{demo_place}"',
             fontsize=18, fontweight='bold', y=0.98)

# Plot 1: Similarity scores
ax1 = fig.add_subplot(2, 2, 1)
colors_sim = plt.cm.YlOrRd(np.array(rec_similarities))
bars = ax1.barh(rec_names[::-1], rec_similarities[::-1], color=colors_sim[::-1],
                edgecolor='white', linewidth=2)
ax1.set_title('Top 5 Tempat Paling Mirip', fontweight='bold', fontsize=12)
ax1.set_xlabel('Cosine Similarity')
ax1.set_xlim(0, 1.1)
for bar, score in zip(bars, rec_similarities[::-1]):
    ax1.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2,
             f'{score:.3f}', va='center', fontweight='bold', fontsize=10)

# Plot 2: Rating perbandingan
ax2 = fig.add_subplot(2, 2, 2)
all_names = [demo_place] + rec_names
all_ratings = [df_wisata.iloc[demo_place_idx]['Rating']] + rec_ratings
colors_bar = ['#e74c3c'] + ['#3498db'] * 5
bars = ax2.barh(all_names[::-1], all_ratings[::-1], color=colors_bar[::-1],
                edgecolor='white', linewidth=2)
ax2.set_title('Perbandingan Rating', fontweight='bold', fontsize=12)
ax2.set_xlabel('Rating')
ax2.set_xlim(0, 5.5)

# Plot 3: Kategori rekomendasi
ax3 = fig.add_subplot(2, 2, 3)
cat_counts = pd.Series(rec_categories).value_counts()
ax3.pie(cat_counts.values, labels=cat_counts.index, autopct='%1.0f%%',
        colors=sns.color_palette('Set2', len(cat_counts)),
        textprops={'fontsize': 11, 'fontweight': 'bold'},
        wedgeprops={'edgecolor': 'white', 'linewidth': 2})
ax3.set_title('Kategori Rekomendasi', fontweight='bold', fontsize=12)

# Plot 4: Info tempat asli
ax4 = fig.add_subplot(2, 2, 4)
ax4.axis('off')
info_text = (
    f"TEMPAT YANG DISUKAI:\n\n"
    f"Nama     : {demo_place}\n"
    f"Kategori : {df_wisata.iloc[demo_place_idx]['Category']}\n"
    f"Kota     : {df_wisata.iloc[demo_place_idx]['City']}\n"
    f"Rating   : {df_wisata.iloc[demo_place_idx]['Rating']}\n"
    f"Harga    : Rp {df_wisata.iloc[demo_place_idx]['Price']:,.0f}\n\n"
    f"METODE:\n"
    f"Content-Based Filtering\n"
    f"(Cosine Similarity pada fitur\n"
    f" kategori, kota, harga, rating)"
)
ax4.text(0.1, 0.5, info_text, fontsize=12, verticalalignment='center',
         fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig('output/p7_fig5.png', dpi=100, bbox_inches='tight'); plt.close()

# =============================================
# COBA SENDIRI!
# =============================================

print('=== DAFTAR DESTINASI WISATA ===')
print('Pilih salah satu untuk mendapatkan rekomendasi:\n')

# Tampilkan 20 tempat populer
popular = df_wisata.nlargest(20, 'Rating')[['Place_Name', 'Category', 'City', 'Rating']]
popular = popular.reset_index(drop=True)
popular.index = popular.index + 1
print(popular.to_string())

print('\n--- Masukkan nama tempat di bawah ini ---')

# GANTI NAMA TEMPAT DI BAWAH INI!
TEMPAT_FAVORIT_KAMU = df_wisata['Place_Name'].iloc[0]  # Ganti dengan nama dari daftar di atas

result = rekomendasi_content_based(TEMPAT_FAVORIT_KAMU, top_n=5)
if result is not None:
    print(result.to_string())

print('\nScript selesai. Semua figur disimpan di folder output/')
