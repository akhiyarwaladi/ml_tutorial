# =============================================================================
# Pertemuan 2: Sentiment Analysis Review Produk Indonesia
# Converted from Jupyter Notebook to standalone Python script
# =============================================================================

import matplotlib
matplotlib.use('Agg')

import os
os.chdir(r'C:\Users\MyPC PRO\Documents\ml_tutorial')
os.makedirs('output', exist_ok=True)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import re
import string
import warnings
warnings.filterwarnings('ignore')

sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 12

print('Semua library berhasil di-import!')

# =============================================================================
# 2. Muat Dataset
# =============================================================================
print('\n' + '=' * 60)
print('  2. MUAT DATASET')
print('=' * 60)

df = pd.read_csv('datasets/prdect-id-indonesian-emotion-classification/Product Reviews Dataset for Emotions Classification Tasks - Indonesian (PRDECT-ID) Dataset/PRDECT-ID Dataset.csv')

print(f'\nDataset berhasil dimuat!')
print(f'Jumlah review : {len(df)}')
print(f'Jumlah kolom  : {df.shape[1]}')
print(f'\nKolom yang tersedia:')
print(df.columns.tolist())

# Lihat 5 review pertama
print('\n--- 5 Review Pertama ---')
print(df.head())

# =============================================================================
# 3. Exploratory Data Analysis (EDA)
# =============================================================================
print('\n' + '=' * 60)
print('  3. EXPLORATORY DATA ANALYSIS')
print('=' * 60)

print('=== INFO DATASET ===')
print(df.info())
print()

# Tampilkan beberapa contoh review
print('=== CONTOH REVIEW ===')
# Cari kolom yang berisi text review
text_cols = df.select_dtypes(include='object').columns.tolist()
print(f'Kolom teks: {text_cols}')

# Identifikasi kolom review dan emosi secara otomatis
review_col = None
label_col = None

for col in df.columns:
    col_lower = col.lower()
    # Cari kolom review
    if 'review' in col_lower or 'text' in col_lower or 'content' in col_lower:
        if df[col].dtype == 'object' and df[col].str.len().mean() > 20:
            review_col = col
    # Cari kolom label/emosi
    if 'label' in col_lower or 'emotion' in col_lower or 'sentiment' in col_lower:
        label_col = col

# Fallback: gunakan kolom teks terpanjang sebagai review
if review_col is None:
    text_cols_obj = df.select_dtypes(include='object').columns
    avg_lens = {col: df[col].astype(str).str.len().mean() for col in text_cols_obj}
    review_col = max(avg_lens, key=avg_lens.get)

if label_col is None:
    for col in df.columns:
        if df[col].nunique() <= 10 and df[col].dtype == 'object':
            label_col = col
            break

print(f'Kolom review : {review_col}')
print(f'Kolom label  : {label_col}')
print()

# Tampilkan contoh
for i in range(3):
    print(f'--- Review {i+1} ---')
    print(f'Teks  : {str(df[review_col].iloc[i])[:200]}...')
    if label_col:
        print(f'Emosi : {df[label_col].iloc[i]}')
    print()

# Distribusi emosi/label
fig_num = 1

if label_col:
    plt.figure(figsize=(10, 6))
    label_counts = df[label_col].value_counts()

    colors = {'Happy': '#2ecc71', 'Love': '#e91e63', 'Anger': '#e74c3c',
              'Sadness': '#3498db', 'Fear': '#9b59b6'}
    bar_colors = [colors.get(label, '#95a5a6') for label in label_counts.index]

    bars = plt.bar(label_counts.index, label_counts.values, color=bar_colors,
                   edgecolor='white', linewidth=2)
    plt.title('Distribusi Emosi dalam Review Tokopedia', fontweight='bold', fontsize=14)
    plt.xlabel('Emosi')
    plt.ylabel('Jumlah Review')

    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 10,
                 f'{int(height)}', ha='center', fontweight='bold', fontsize=12)
    plt.savefig(f'output/p2_fig{fig_num}.png', dpi=100, bbox_inches='tight'); plt.close()
    fig_num += 1
else:
    print('Kolom label tidak ditemukan. Kita akan membuat label sendiri dengan NLP!')

# Distribusi panjang review
df['panjang_review'] = df[review_col].astype(str).str.len()

plt.figure(figsize=(10, 5))
sns.histplot(data=df, x='panjang_review', bins=50, kde=True, color='steelblue')
plt.title('Distribusi Panjang Review (jumlah karakter)', fontweight='bold')
plt.xlabel('Panjang Review (karakter)')
plt.ylabel('Jumlah')
plt.axvline(df['panjang_review'].mean(), color='red', linestyle='--',
            label=f"Rata-rata: {df['panjang_review'].mean():.0f} karakter")
plt.legend()
plt.savefig(f'output/p2_fig{fig_num}.png', dpi=100, bbox_inches='tight'); plt.close()
fig_num += 1

print(f"Review terpendek : {df['panjang_review'].min()} karakter")
print(f"Review terpanjang: {df['panjang_review'].max()} karakter")
print(f"Rata-rata        : {df['panjang_review'].mean():.0f} karakter")

# =============================================================================
# 4. Text Preprocessing (Membersihkan Teks)
# =============================================================================
print('\n' + '=' * 60)
print('  4. TEXT PREPROCESSING')
print('=' * 60)

# Stopwords Bahasa Indonesia
stopwords_id = set([
    'yang', 'di', 'dan', 'ini', 'itu', 'dengan', 'untuk', 'pada', 'adalah',
    'dari', 'dalam', 'tidak', 'akan', 'juga', 'sudah', 'saya', 'ke', 'karena',
    'ada', 'bisa', 'atau', 'telah', 'oleh', 'saat', 'secara', 'jika', 'harus',
    'bagi', 'para', 'mereka', 'kami', 'kita', 'anda', 'nya', 'tapi', 'namun',
    'lagi', 'belum', 'kalau', 'masih', 'sangat', 'lebih', 'ya', 'dong', 'sih',
    'nih', 'lah', 'kok', 'deh', 'kan', 'yg', 'gak', 'ga', 'ngga', 'nggak',
    'udah', 'udh', 'aja', 'banget', 'bgt', 'sm', 'dr', 'tp', 'klo', 'krn',
    'jd', 'jg', 'sdh', 'blm', 'dgn', 'utk', 'sy', 'dll', 'dsb', 'dst',
    'the', 'and', 'is', 'it', 'to', 'of', 'this', 'that', 'was', 'se',
    'ber', 'ter', 'me', 'di', 'ke', 'per', 'lah', 'kah', 'pun', 'pula'
])

def bersihkan_teks(text):
    """
    Membersihkan teks review:
    1. Lowercase (huruf kecil semua)
    2. Hapus angka
    3. Hapus tanda baca
    4. Hapus spasi berlebih
    5. Hapus stopwords
    """
    text = str(text).lower()                          # 1. Lowercase
    text = re.sub(r'\d+', '', text)                   # 2. Hapus angka
    text = re.sub(r'[^\w\s]', ' ', text)              # 3. Hapus tanda baca
    text = re.sub(r'\s+', ' ', text).strip()          # 4. Hapus spasi berlebih

    # 5. Hapus stopwords
    kata_kata = text.split()
    kata_bersih = [kata for kata in kata_kata if kata not in stopwords_id and len(kata) > 2]

    return ' '.join(kata_bersih)

# Terapkan ke semua review
df['review_bersih'] = df[review_col].apply(bersihkan_teks)

# Bandingkan sebelum dan sesudah
print('=== PERBANDINGAN SEBELUM & SESUDAH PREPROCESSING ===')
for i in range(3):
    print(f'\n--- Review {i+1} ---')
    print(f'SEBELUM : {str(df[review_col].iloc[i])[:150]}')
    print(f'SESUDAH : {df["review_bersih"].iloc[i][:150]}')

# =============================================================================
# 5. WordCloud: Visualisasi Kata Populer
# =============================================================================
print('\n' + '=' * 60)
print('  5. WORDCLOUD')
print('=' * 60)

# WordCloud dari SEMUA review
semua_teks = ' '.join(df['review_bersih'].dropna())

wordcloud_all = WordCloud(
    width=1200, height=600,
    background_color='white',
    colormap='viridis',
    max_words=100,
    max_font_size=150
).generate(semua_teks)

plt.figure(figsize=(15, 7))
plt.imshow(wordcloud_all, interpolation='bilinear')
plt.axis('off')
plt.title('WordCloud: Kata Paling Sering Muncul di Review Tokopedia',
          fontweight='bold', fontsize=16, pad=20)
plt.savefig(f'output/p2_fig{fig_num}.png', dpi=100, bbox_inches='tight'); plt.close()
fig_num += 1

# WordCloud per EMOSI (jika label tersedia)
if label_col:
    unique_labels = df[label_col].dropna().unique()
    n_labels = len(unique_labels)

    color_maps = {'Happy': 'Greens', 'Love': 'RdPu', 'Anger': 'Reds',
                  'Sadness': 'Blues', 'Fear': 'Purples'}

    fig, axes = plt.subplots(1, min(n_labels, 5), figsize=(6 * min(n_labels, 5), 5))
    if n_labels == 1:
        axes = [axes]

    for idx, label in enumerate(unique_labels[:5]):
        teks_label = ' '.join(df[df[label_col] == label]['review_bersih'].dropna())
        if len(teks_label.strip()) == 0:
            continue

        wc = WordCloud(
            width=600, height=400,
            background_color='white',
            colormap=color_maps.get(label, 'viridis'),
            max_words=50
        ).generate(teks_label)

        axes[idx].imshow(wc, interpolation='bilinear')
        axes[idx].axis('off')
        axes[idx].set_title(f'{label}', fontweight='bold', fontsize=14)

    plt.suptitle('WordCloud per Emosi: Kata Apa yang Muncul?',
                 fontweight='bold', fontsize=16, y=1.05)
    plt.tight_layout()
    plt.savefig(f'output/p2_fig{fig_num}.png', dpi=100, bbox_inches='tight'); plt.close()
    fig_num += 1

    print('Perhatikan perbedaan kata antara emosi Happy vs Anger!')

# Top 15 kata paling sering muncul
from collections import Counter

semua_kata = semua_teks.split()
kata_counter = Counter(semua_kata)
top_15 = kata_counter.most_common(15)

kata_list = [k[0] for k in top_15]
freq_list = [k[1] for k in top_15]

plt.figure(figsize=(12, 6))
bars = plt.barh(kata_list[::-1], freq_list[::-1], color=sns.color_palette('viridis', 15))
plt.title('Top 15 Kata Paling Sering Muncul di Review', fontweight='bold', fontsize=14)
plt.xlabel('Frekuensi')

for bar in bars:
    width = bar.get_width()
    plt.text(width + 5, bar.get_y() + bar.get_height()/2,
             f'{int(width)}', va='center', fontweight='bold')
plt.savefig(f'output/p2_fig{fig_num}.png', dpi=100, bbox_inches='tight'); plt.close()
fig_num += 1

# =============================================================================
# 6. Sentiment Analysis dengan TextBlob
# =============================================================================
print('\n' + '=' * 60)
print('  6. SENTIMENT ANALYSIS (TextBlob)')
print('=' * 60)

from textblob import TextBlob

def analisis_sentimen_textblob(text):
    """
    Menganalisis sentimen teks menggunakan TextBlob.
    Return: polarity score (-1 sampai +1)
    """
    blob = TextBlob(str(text))
    return blob.sentiment.polarity

def label_sentimen(score):
    """Konversi skor menjadi label Positif/Negatif/Netral"""
    if score > 0.1:
        return 'Positif'
    elif score < -0.1:
        return 'Negatif'
    else:
        return 'Netral'

# Hitung sentimen untuk setiap review
print('Menghitung sentimen... (ini mungkin perlu beberapa detik)')
df['skor_sentimen'] = df[review_col].apply(analisis_sentimen_textblob)
df['sentimen'] = df['skor_sentimen'].apply(label_sentimen)

# Hasil
print('\n=== DISTRIBUSI SENTIMEN (TextBlob) ===')
print(df['sentimen'].value_counts())
print(f"\nRata-rata skor sentimen: {df['skor_sentimen'].mean():.4f}")

# Visualisasi distribusi sentimen
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Pie chart sentimen
sentimen_counts = df['sentimen'].value_counts()
colors_sent = {'Positif': '#2ecc71', 'Netral': '#f39c12', 'Negatif': '#e74c3c'}
pie_colors = [colors_sent.get(s, '#95a5a6') for s in sentimen_counts.index]

axes[0].pie(sentimen_counts.values, labels=sentimen_counts.index,
            colors=pie_colors, autopct='%1.1f%%',
            textprops={'fontsize': 13, 'fontweight': 'bold'},
            wedgeprops={'edgecolor': 'white', 'linewidth': 2})
axes[0].set_title('Proporsi Sentimen Review', fontweight='bold', fontsize=14)

# Histogram skor sentimen
axes[1].hist(df['skor_sentimen'], bins=40, color='steelblue',
             edgecolor='white', alpha=0.8)
axes[1].axvline(0, color='red', linestyle='--', linewidth=2, label='Netral (0)')
axes[1].axvline(df['skor_sentimen'].mean(), color='orange', linestyle='--',
                linewidth=2, label=f"Rata-rata ({df['skor_sentimen'].mean():.3f})")
axes[1].set_title('Distribusi Skor Sentimen', fontweight='bold', fontsize=14)
axes[1].set_xlabel('Skor Sentimen (-1 = Negatif, +1 = Positif)')
axes[1].set_ylabel('Jumlah Review')
axes[1].legend(fontsize=11)

plt.tight_layout()
plt.savefig(f'output/p2_fig{fig_num}.png', dpi=100, bbox_inches='tight'); plt.close()
fig_num += 1

# Contoh review Positif vs Negatif
print('=' * 60)
print('CONTOH REVIEW PALING POSITIF')
print('=' * 60)
top_positif = df.nlargest(3, 'skor_sentimen')
for _, row in top_positif.iterrows():
    print(f'  Skor: {row["skor_sentimen"]:.3f}')
    print(f'  Review: {str(row[review_col])[:200]}')
    print()

print('=' * 60)
print('CONTOH REVIEW PALING NEGATIF')
print('=' * 60)
top_negatif = df.nsmallest(3, 'skor_sentimen')
for _, row in top_negatif.iterrows():
    print(f'  Skor: {row["skor_sentimen"]:.3f}')
    print(f'  Review: {str(row[review_col])[:200]}')
    print()

# =============================================================================
# 7. Sentiment Analysis dengan IndoBERT
# =============================================================================
print('\n' + '=' * 60)
print('  7. SENTIMENT ANALYSIS (IndoBERT)')
print('=' * 60)

INDOBERT_OK = False
try:
    from transformers import pipeline

    print('Memuat model IndoBERT untuk sentiment analysis...')
    print('(Pertama kali mungkin perlu download ~500MB)\n')

    sentiment_pipeline = pipeline(
        'sentiment-analysis',
        model='mdhugol/indonesia-bert-sentiment-classification'
    )

    print('Model berhasil dimuat!')
    INDOBERT_OK = True
except Exception as e:
    print(f'IndoBERT tidak tersedia di environment ini: {e}')
    print('Bagian IndoBERT di-skip. Di Google Colab, IndoBERT akan berjalan normal.')
    print('Melanjutkan dengan hasil TextBlob saja...\n')

if INDOBERT_OK:
    # Test dengan contoh kalimat
    contoh_kalimat = [
        "Barangnya bagus banget, pengiriman cepat, penjual ramah!",
        "Mengecewakan, barang tidak sesuai deskripsi. Minta refund.",
        "Lumayan lah untuk harga segini, packaging biasa aja.",
        "Produk sampah! Baru pakai 2 hari sudah rusak!",
        "Recommended seller! Sudah beli 3 kali selalu puas."
    ]

    print('=== TEST SENTIMEN KALIMAT BAHASA INDONESIA ===')
    print()
    for kalimat in contoh_kalimat:
        hasil = sentiment_pipeline(kalimat[:512])[0]
        label = hasil['label']
        score = hasil['score']

        if 'positive' in label.lower() or 'positif' in label.lower():
            icon = '[+]'
        elif 'negative' in label.lower() or 'negatif' in label.lower():
            icon = '[-]'
        else:
            icon = '[o]'

        print(f'  {icon} {label} ({score:.2%}) | "{kalimat}"')

    # Analisis sentimen dengan IndoBERT untuk sample data
    SAMPLE_SIZE = 50

    df_sample = df.sample(n=min(SAMPLE_SIZE, len(df)), random_state=42).copy()

    print(f'\nMenganalisis {len(df_sample)} review dengan IndoBERT...')

    hasil_indobert = []
    for i, text in enumerate(df_sample[review_col]):
        try:
            result = sentiment_pipeline(str(text)[:512])[0]
            hasil_indobert.append(result['label'])
        except:
            hasil_indobert.append('Unknown')

    df_sample['sentimen_indobert'] = hasil_indobert

    print(f'Selesai! Hasil analisis IndoBERT:')
    print(df_sample['sentimen_indobert'].value_counts())

    # Visualisasi perbandingan TextBlob vs IndoBERT
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    textblob_counts = df_sample['sentimen'].value_counts()
    axes[0].bar(textblob_counts.index, textblob_counts.values,
                color=['#2ecc71', '#f39c12', '#e74c3c'][:len(textblob_counts)],
                edgecolor='white', linewidth=2)
    axes[0].set_title('Hasil TextBlob (English-based)', fontweight='bold', fontsize=13)
    axes[0].set_ylabel('Jumlah Review')
    for i, v in enumerate(textblob_counts.values):
        axes[0].text(i, v + 2, str(v), ha='center', fontweight='bold')

    indobert_counts = df_sample['sentimen_indobert'].value_counts()
    axes[1].bar(indobert_counts.index, indobert_counts.values,
                color=sns.color_palette('Set2', len(indobert_counts)),
                edgecolor='white', linewidth=2)
    axes[1].set_title('Hasil IndoBERT (Indonesian-based)', fontweight='bold', fontsize=13)
    axes[1].set_ylabel('Jumlah Review')
    for i, v in enumerate(indobert_counts.values):
        axes[1].text(i, v + 2, str(v), ha='center', fontweight='bold')

    plt.suptitle('Perbandingan: TextBlob vs IndoBERT',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'output/p2_fig{fig_num}.png', dpi=100, bbox_inches='tight'); plt.close()
    fig_num += 1

    print('IndoBERT lebih akurat karena memahami konteks Bahasa Indonesia!')
else:
    print('IndoBERT comparison skipped (not available locally).')

# =============================================================================
# 8. Insight Bisnis: Apa yang Pelanggan Katakan?
# =============================================================================
print('\n' + '=' * 60)
print('  8. INSIGHT BISNIS')
print('=' * 60)

# Kata yang paling sering muncul di review POSITIF vs NEGATIF
review_positif = ' '.join(df[df['sentimen'] == 'Positif']['review_bersih'].dropna())
review_negatif = ' '.join(df[df['sentimen'] == 'Negatif']['review_bersih'].dropna())

# Hitung kata paling sering
kata_positif = Counter(review_positif.split()).most_common(10)
kata_negatif = Counter(review_negatif.split()).most_common(10)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Review Positif
if kata_positif:
    kata_p = [k[0] for k in kata_positif][::-1]
    freq_p = [k[1] for k in kata_positif][::-1]
    axes[0].barh(kata_p, freq_p, color='#2ecc71', edgecolor='white')
    axes[0].set_title('Top 10 Kata di Review POSITIF', fontweight='bold', fontsize=13)

# Review Negatif
if kata_negatif:
    kata_n = [k[0] for k in kata_negatif][::-1]
    freq_n = [k[1] for k in kata_negatif][::-1]
    axes[1].barh(kata_n, freq_n, color='#e74c3c', edgecolor='white')
    axes[1].set_title('Top 10 Kata di Review NEGATIF', fontweight='bold', fontsize=13)

plt.suptitle('Apa yang Pelanggan Suka vs Tidak Suka?',
             fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(f'output/p2_fig{fig_num}.png', dpi=100, bbox_inches='tight'); plt.close()
fig_num += 1

# =============================================================================
# Fitur: Analisis Review Kamu Sendiri
# =============================================================================
print('\n' + '=' * 60)
print('  ANALISIS REVIEW INTERAKTIF')
print('=' * 60)

def analisis_review(teks_review):
    """Analisis sentimen dari teks review yang diinput."""
    print(f'\nReview: "{teks_review}"')
    print('-' * 50)

    # TextBlob
    skor_tb = analisis_sentimen_textblob(teks_review)
    label_tb = label_sentimen(skor_tb)
    print(f'TextBlob  : {label_tb} (skor: {skor_tb:.3f})')

    # IndoBERT (hanya jika tersedia)
    if INDOBERT_OK:
        try:
            hasil_ib = sentiment_pipeline(teks_review[:512])[0]
            print(f'IndoBERT  : {hasil_ib["label"]} (confidence: {hasil_ib["score"]:.2%})')
        except:
            print('IndoBERT  : (error - coba kalimat yang lebih pendek)')
    else:
        print('IndoBERT  : (tidak tersedia di environment ini)')


# --- COBA SENDIRI! Ganti teks di bawah ini ---
analisis_review("Barangnya bagus, sesuai deskripsi, seller fast response")
analisis_review("Kecewa berat, barang rusak dan penjual tidak mau tanggung jawab")
analisis_review("Harga murah tapi kualitas lumayan oke lah")

# =============================================================================
# 9. Laporan untuk Manajemen
# =============================================================================

total_review = len(df)
sentimen_dist = df['sentimen'].value_counts()
pct_positif = sentimen_dist.get('Positif', 0) / total_review * 100
pct_negatif = sentimen_dist.get('Negatif', 0) / total_review * 100
pct_netral = sentimen_dist.get('Netral', 0) / total_review * 100

print('=' * 60)
print('  LAPORAN SENTIMENT ANALYSIS - REVIEW PRODUK TOKOPEDIA')
print('=' * 60)
print(f'\n  Total review dianalisis  : {total_review:,}')
print(f'  Periode                  : Dataset PRDECT-ID')
print(f'\n  --- Distribusi Sentimen ---')
print(f'  Positif  : {pct_positif:5.1f}%  ({sentimen_dist.get("Positif", 0):,} review)')
print(f'  Netral   : {pct_netral:5.1f}%  ({sentimen_dist.get("Netral", 0):,} review)')
print(f'  Negatif  : {pct_negatif:5.1f}%  ({sentimen_dist.get("Negatif", 0):,} review)')
print(f'\n  --- Skor Sentimen ---')
print(f'  Rata-rata : {df["skor_sentimen"].mean():.4f} (skala -1 sampai +1)')
print(f'  Median    : {df["skor_sentimen"].median():.4f}')
print(f'\n  --- Top 5 Kata Positif ---')
for kata, freq in (kata_positif or [])[:5]:
    print(f'    "{kata}" ({freq}x)')
print(f'\n  --- Top 5 Kata Negatif ---')
for kata, freq in (kata_negatif or [])[:5]:
    print(f'    "{kata}" ({freq}x)')
print(f'\n  --- Rekomendasi Aksi ---')
if pct_negatif > 30:
    print('  [!] Tingkat sentimen negatif TINGGI (>30%)')
    print('  -> Prioritaskan investigasi keluhan pelanggan')
    print('  -> Review kebijakan return/refund')
elif pct_negatif > 15:
    print('  [~] Tingkat sentimen negatif MODERAT (15-30%)')
    print('  -> Monitor review negatif secara berkala')
    print('  -> Tingkatkan quality control produk')
else:
    print('  [v] Tingkat sentimen negatif RENDAH (<15%)')
    print('  -> Pertahankan kualitas layanan')
    print('  -> Manfaatkan review positif untuk marketing')
print('\n' + '=' * 60)

print(f'\nSemua {fig_num - 1} figure telah disimpan di folder output/')
print('Selesai!')
