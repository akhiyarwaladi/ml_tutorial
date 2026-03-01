import matplotlib
matplotlib.use('Agg')

import os
os.chdir(r'C:\Users\MyPC PRO\Documents\ml_tutorial')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve)
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')

sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 12

print('Library berhasil di-import!')

# ===================================================================
# 2. Muat Dataset
# ===================================================================

os.makedirs('output', exist_ok=True)

df = pd.read_csv('datasets/online-payment-fraud-detection/onlinefraud.csv')
print(f'\nDataset: {df.shape[0]:,} transaksi, {df.shape[1]} kolom')
print(f'Kolom: {df.columns.tolist()}')

# Kontekstualisasi ke Indonesia
# Rename kolom agar lebih familiar
rename_map = {
    'step': 'jam',
    'type': 'tipe_transaksi',
    'amount': 'jumlah',
    'nameOrig': 'pengirim',
    'oldbalanceOrg': 'saldo_awal_pengirim',
    'newbalanceOrig': 'saldo_akhir_pengirim',
    'nameDest': 'penerima',
    'oldbalanceDest': 'saldo_awal_penerima',
    'newbalanceDest': 'saldo_akhir_penerima',
    'isFraud': 'is_fraud',
    'isFlaggedFraud': 'is_flagged_fraud'
}
df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

# Rename tipe transaksi ke Bahasa Indonesia
if 'tipe_transaksi' in df.columns:
    type_map = {
        'CASH_OUT': 'Tarik Tunai',
        'PAYMENT': 'Pembayaran',
        'CASH_IN': 'Isi Saldo',
        'TRANSFER': 'Transfer',
        'DEBIT': 'Debit'
    }
    df['tipe_transaksi'] = df['tipe_transaksi'].map(type_map).fillna(df['tipe_transaksi'])

print(df.head())

# ===================================================================
# 3. EDA: Memahami Pola Fraud
# ===================================================================

# Berapa persen transaksi yang fraud?
fraud_counts = df['is_fraud'].value_counts()
fraud_pct = df['is_fraud'].mean() * 100

print('=== DISTRIBUSI FRAUD ===')
print(f'Normal : {fraud_counts[0]:>10,} transaksi ({100-fraud_pct:.2f}%)')
print(f'Fraud  : {fraud_counts[1]:>10,} transaksi ({fraud_pct:.2f}%)')
print(f'\nRasio  : 1 fraud per {int(fraud_counts[0]/fraud_counts[1])} transaksi normal!')
print(f'\nIni yang disebut IMBALANCED DATA - fraud sangat jarang terjadi.')

# Visualisasi
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Bar chart
bars = axes[0].bar(['Normal', 'Fraud'], fraud_counts.values,
                    color=['#2ecc71', '#e74c3c'], edgecolor='white', linewidth=2)
axes[0].set_title('Jumlah Transaksi: Normal vs Fraud', fontweight='bold')
axes[0].set_ylabel('Jumlah')
for bar in bars:
    axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                 f'{int(bar.get_height()):,}', ha='center', va='bottom', fontweight='bold')

# Pie chart
axes[1].pie([100-fraud_pct, fraud_pct], labels=['Normal', 'Fraud'],
            colors=['#2ecc71', '#e74c3c'], autopct='%1.2f%%',
            textprops={'fontsize': 13, 'fontweight': 'bold'},
            wedgeprops={'edgecolor': 'white', 'linewidth': 2},
            explode=[0, 0.1])
axes[1].set_title('Proporsi Fraud', fontweight='bold')

plt.tight_layout()
plt.savefig('output/p5_fig1.png', dpi=100, bbox_inches='tight'); plt.close()

# Tipe transaksi mana yang paling rawan fraud?
if 'tipe_transaksi' in df.columns:
    fraud_by_type = df.groupby('tipe_transaksi')['is_fraud'].agg(['sum', 'count', 'mean'])
    fraud_by_type.columns = ['jumlah_fraud', 'total_transaksi', 'persen_fraud']
    fraud_by_type['persen_fraud'] = (fraud_by_type['persen_fraud'] * 100).round(3)
    fraud_by_type = fraud_by_type.sort_values('persen_fraud', ascending=False)

    print('=== FRAUD PER TIPE TRANSAKSI ===')
    print(fraud_by_type.to_string())

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Jumlah fraud per tipe
    axes[0].barh(fraud_by_type.index, fraud_by_type['jumlah_fraud'],
                 color='#e74c3c', edgecolor='white')
    axes[0].set_title('Jumlah Kasus Fraud per Tipe', fontweight='bold')
    axes[0].set_xlabel('Jumlah Fraud')

    # Persentase fraud per tipe
    axes[1].barh(fraud_by_type.index, fraud_by_type['persen_fraud'],
                 color='#f39c12', edgecolor='white')
    axes[1].set_title('Persentase Fraud per Tipe (%)', fontweight='bold')
    axes[1].set_xlabel('% Fraud')

    plt.tight_layout()
    plt.savefig('output/p5_fig2.png', dpi=100, bbox_inches='tight'); plt.close()

# Distribusi jumlah transaksi: fraud vs normal
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Normal transactions
axes[0].hist(df[df['is_fraud'] == 0]['jumlah'], bins=50,
             color='#2ecc71', alpha=0.7, edgecolor='white')
axes[0].set_title('Distribusi Jumlah - Transaksi NORMAL', fontweight='bold')
axes[0].set_xlabel('Jumlah Transaksi (Rp)')
axes[0].set_ylabel('Frekuensi')

# Fraud transactions
axes[1].hist(df[df['is_fraud'] == 1]['jumlah'], bins=50,
             color='#e74c3c', alpha=0.7, edgecolor='white')
axes[1].set_title('Distribusi Jumlah - Transaksi FRAUD', fontweight='bold')
axes[1].set_xlabel('Jumlah Transaksi (Rp)')

plt.tight_layout()
plt.savefig('output/p5_fig3.png', dpi=100, bbox_inches='tight'); plt.close()

print(f'Rata-rata transaksi normal: Rp {df[df["is_fraud"]==0]["jumlah"].mean():,.0f}')
print(f'Rata-rata transaksi fraud : Rp {df[df["is_fraud"]==1]["jumlah"].mean():,.0f}')
print(f'\nFraud cenderung melibatkan jumlah yang LEBIH BESAR!')

# ===================================================================
# 4. Feature Engineering & Preprocessing
# ===================================================================

# Buat fitur baru yang bisa mendeteksi anomali
df_model = df.copy()

# Fitur 1: Selisih saldo pengirim (apakah saldo berkurang sesuai jumlah transfer?)
if 'saldo_awal_pengirim' in df_model.columns:
    df_model['selisih_saldo_pengirim'] = df_model['saldo_awal_pengirim'] - df_model['saldo_akhir_pengirim']
    df_model['error_saldo_pengirim'] = df_model['selisih_saldo_pengirim'] - df_model['jumlah']

# Fitur 2: Selisih saldo penerima
if 'saldo_awal_penerima' in df_model.columns:
    df_model['selisih_saldo_penerima'] = df_model['saldo_akhir_penerima'] - df_model['saldo_awal_penerima']
    df_model['error_saldo_penerima'] = df_model['selisih_saldo_penerima'] - df_model['jumlah']

print('Fitur baru ditambahkan!')
print(f'Total fitur: {df_model.shape[1]} kolom')

# Siapkan data untuk model
# Hapus kolom yang tidak bisa dipakai untuk prediksi
drop_cols = [col for col in df_model.columns if any(kw in col.lower()
             for kw in ['pengirim', 'penerima', 'nameorig', 'namedest',
                        'is_flagged', 'flagged'])]

# One-hot encoding untuk tipe transaksi
if 'tipe_transaksi' in df_model.columns:
    df_encoded = pd.get_dummies(df_model, columns=['tipe_transaksi'], prefix='tipe')
else:
    df_encoded = df_model.copy()

# Drop kolom string dan yang tidak relevan
for col in drop_cols:
    if col in df_encoded.columns:
        df_encoded = df_encoded.drop(columns=[col])

# Drop remaining object columns
obj_cols = df_encoded.select_dtypes(include='object').columns.tolist()
if obj_cols:
    df_encoded = df_encoded.drop(columns=obj_cols)

# Pisahkan X dan y
y = df_encoded['is_fraud']
X = df_encoded.drop(columns=['is_fraud'])

# Handle infinity dan NaN
X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

print(f'Fitur (X): {X.shape[1]} kolom: {X.columns.tolist()}')
print(f'Target (y): is_fraud')
print(f'Total data: {len(X):,} transaksi')

# Ambil sample agar training lebih cepat (dataset besar)
SAMPLE_SIZE = min(100000, len(X))
if len(X) > SAMPLE_SIZE:
    # Stratified sampling agar proporsi fraud tetap
    from sklearn.model_selection import StratifiedShuffleSplit
    sss = StratifiedShuffleSplit(n_splits=1, test_size=SAMPLE_SIZE/len(X), random_state=42)
    for _, sample_idx in sss.split(X, y):
        X = X.iloc[sample_idx]
        y = y.iloc[sample_idx]
    print(f'\nSampled ke {len(X):,} transaksi (proporsional)')

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                    random_state=42, stratify=y)
print(f'Training: {len(X_train):,} | Testing: {len(X_test):,}')
print(f'Fraud di training: {y_train.sum():,} ({y_train.mean()*100:.2f}%)')

# ===================================================================
# 5. SMOTE: Menangani Imbalanced Data
# ===================================================================

# SEBELUM SMOTE
print('=== SEBELUM SMOTE ===')
print(f'Normal : {(y_train == 0).sum():,}')
print(f'Fraud  : {(y_train == 1).sum():,}')
print(f'Rasio  : 1:{int((y_train==0).sum()/(y_train==1).sum())}')

# Terapkan SMOTE
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

print(f'\n=== SETELAH SMOTE ===')
print(f'Normal : {(y_train_smote == 0).sum():,}')
print(f'Fraud  : {(y_train_smote == 1).sum():,}')
print(f'Rasio  : 1:1 (seimbang!)')

# Visualisasi
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Sebelum SMOTE
before = [int((y_train == 0).sum()), int((y_train == 1).sum())]
axes[0].bar(['Normal', 'Fraud'], before, color=['#2ecc71', '#e74c3c'], edgecolor='white')
axes[0].set_title('SEBELUM SMOTE', fontweight='bold', fontsize=13)
axes[0].set_ylabel('Jumlah')
for i, v in enumerate(before):
    axes[0].text(i, v, f'{v:,}', ha='center', va='bottom', fontweight='bold')

# Setelah SMOTE
after = [int((y_train_smote == 0).sum()), int((y_train_smote == 1).sum())]
axes[1].bar(['Normal', 'Fraud'], after, color=['#2ecc71', '#e74c3c'], edgecolor='white')
axes[1].set_title('SETELAH SMOTE', fontweight='bold', fontsize=13)
axes[1].set_ylabel('Jumlah')
for i, v in enumerate(after):
    axes[1].text(i, v, f'{v:,}', ha='center', va='bottom', fontweight='bold')

plt.suptitle('SMOTE: Menyeimbangkan Data Training', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig('output/p5_fig4.png', dpi=100, bbox_inches='tight'); plt.close()

# ===================================================================
# 6. Training Model
# ===================================================================

# Normalisasi fitur
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_smote)
X_test_scaled = scaler.transform(X_test)

# =============================================
# MODEL 1: LOGISTIC REGRESSION
# =============================================
print('Training Logistic Regression...')
model_lr = LogisticRegression(max_iter=1000, random_state=42)
model_lr.fit(X_train_scaled, y_train_smote)
y_pred_lr = model_lr.predict(X_test_scaled)
y_prob_lr = model_lr.predict_proba(X_test_scaled)[:, 1]
print('Logistic Regression selesai!')

# =============================================
# MODEL 2: RANDOM FOREST
# =============================================
print('\nTraining Random Forest...')
model_rf = RandomForestClassifier(n_estimators=100, max_depth=10,
                                   random_state=42, n_jobs=-1)
model_rf.fit(X_train_smote, y_train_smote)  # RF tidak perlu scaling
y_pred_rf = model_rf.predict(X_test)
y_prob_rf = model_rf.predict_proba(X_test)[:, 1]
print('Random Forest selesai!')

# ===================================================================
# 7. Evaluasi: Precision vs Recall
# ===================================================================

# Confusion Matrix
fig_counter = 5

def plot_confusion_matrix(y_true, y_pred, title):
    global fig_counter
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(7, 6))

    labels = np.array([[f'True Negative\n{cm[0,0]:,}\n(Normal benar)',
                         f'False Positive\n{cm[0,1]:,}\n(Salah blokir!)'],
                        [f'False Negative\n{cm[1,0]:,}\n(Fraud lolos!)',
                         f'True Positive\n{cm[1,1]:,}\n(Fraud tertangkap)']])

    sns.heatmap(cm, annot=labels, fmt='', cmap='RdYlGn_r',
                xticklabels=['Prediksi: Normal', 'Prediksi: Fraud'],
                yticklabels=['Aktual: Normal', 'Aktual: Fraud'],
                linewidths=2, linecolor='white')
    plt.title(title, fontweight='bold', fontsize=14)
    plt.tight_layout()
    plt.savefig(f'output/p5_fig{fig_counter}.png', dpi=100, bbox_inches='tight'); plt.close()
    fig_counter += 1

# Confusion Matrix untuk kedua model
plot_confusion_matrix(y_test, y_pred_lr, 'Confusion Matrix: Logistic Regression')
plot_confusion_matrix(y_test, y_pred_rf, 'Confusion Matrix: Random Forest')

# Classification Report
print('=' * 60)
print('LOGISTIC REGRESSION')
print('=' * 60)
print(classification_report(y_test, y_pred_lr, target_names=['Normal', 'Fraud']))

print('=' * 60)
print('RANDOM FOREST')
print('=' * 60)
print(classification_report(y_test, y_pred_rf, target_names=['Normal', 'Fraud']))

# Perbandingan visual
metrics_names = ['Accuracy', 'Precision\n(Fraud)', 'Recall\n(Fraud)', 'F1-Score\n(Fraud)', 'AUC-ROC']

lr_metrics = [
    accuracy_score(y_test, y_pred_lr),
    precision_score(y_test, y_pred_lr),
    recall_score(y_test, y_pred_lr),
    f1_score(y_test, y_pred_lr),
    roc_auc_score(y_test, y_prob_lr)
]

rf_metrics = [
    accuracy_score(y_test, y_pred_rf),
    precision_score(y_test, y_pred_rf),
    recall_score(y_test, y_pred_rf),
    f1_score(y_test, y_pred_rf),
    roc_auc_score(y_test, y_prob_rf)
]

x_pos = np.arange(len(metrics_names))
width = 0.35

plt.figure(figsize=(14, 6))
bars1 = plt.bar(x_pos - width/2, lr_metrics, width, label='Logistic Regression',
                color='#3498db', edgecolor='white', linewidth=2)
bars2 = plt.bar(x_pos + width/2, rf_metrics, width, label='Random Forest',
                color='#2ecc71', edgecolor='white', linewidth=2)

for bar in bars1:
    plt.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
             f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
for bar in bars2:
    plt.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
             f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

plt.xticks(x_pos, metrics_names)
plt.ylim(0, 1.15)
plt.title('Perbandingan Model: Logistic Regression vs Random Forest',
          fontweight='bold', fontsize=14)
plt.legend(fontsize=12)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('output/p5_fig7.png', dpi=100, bbox_inches='tight'); plt.close()

# ROC Curve
fpr_lr, tpr_lr, _ = roc_curve(y_test, y_prob_lr)
fpr_rf, tpr_rf, _ = roc_curve(y_test, y_prob_rf)

plt.figure(figsize=(8, 8))
plt.plot(fpr_lr, tpr_lr, 'b-', linewidth=2,
         label=f'Logistic Regression (AUC={roc_auc_score(y_test, y_prob_lr):.3f})')
plt.plot(fpr_rf, tpr_rf, 'g-', linewidth=2,
         label=f'Random Forest (AUC={roc_auc_score(y_test, y_prob_rf):.3f})')
plt.plot([0, 1], [0, 1], 'r--', linewidth=1, label='Random (AUC=0.500)')

plt.title('ROC Curve: Seberapa Baik Model Membedakan Fraud vs Normal',
          fontweight='bold', fontsize=13)
plt.xlabel('False Positive Rate (salah blokir)')
plt.ylabel('True Positive Rate (fraud tertangkap)')
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('output/p5_fig8.png', dpi=100, bbox_inches='tight'); plt.close()

print('AUC mendekati 1.0 = model sangat baik membedakan fraud vs normal')

# ===================================================================
# 8. Feature Importance: Pola Apa yang Menandakan Fraud?
# ===================================================================

# Feature importance dari Random Forest
importance = pd.DataFrame({
    'Fitur': X.columns,
    'Importance': model_rf.feature_importances_
}).sort_values('Importance', ascending=True)

plt.figure(figsize=(10, max(6, len(importance) * 0.5)))
colors_imp = sns.color_palette('YlOrRd', len(importance))
plt.barh(importance['Fitur'], importance['Importance'], color=colors_imp)
plt.title('Feature Importance: Sinyal Terkuat Transaksi Fraud',
          fontweight='bold', fontsize=14)
plt.xlabel('Importance Score')
plt.tight_layout()
plt.savefig('output/p5_fig9.png', dpi=100, bbox_inches='tight'); plt.close()

print('\n=== POLA TRANSAKSI FRAUD ===')
top3 = importance.tail(3).iloc[::-1]
for i, (_, row) in enumerate(top3.iterrows(), 1):
    print(f'  {i}. {row["Fitur"]} (score: {row["Importance"]:.3f})')

# ===================================================================
# 9. Simulasi: Cost-Benefit Analysis
# ===================================================================

cm = confusion_matrix(y_test, y_pred_rf)
tn, fp, fn, tp = cm.ravel()

# Asumsi biaya (simulasi)
avg_fraud_amount = df[df['is_fraud'] == 1]['jumlah'].mean()
cost_false_negative = avg_fraud_amount  # Fraud lolos = perusahaan rugi
cost_false_positive = 50000              # Salah blokir = kompensasi ke user

total_loss_fn = fn * cost_false_negative
total_loss_fp = fp * cost_false_positive
total_saved = tp * avg_fraud_amount

print('=' * 60)
print('COST-BENEFIT ANALYSIS - FRAUD DETECTION MODEL')
print('=' * 60)
print(f'\n  Transaksi yang diuji  : {len(y_test):,}')
print(f'  Fraud tertangkap (TP) : {tp:,}')
print(f'  Fraud lolos (FN)      : {fn:,}')
print(f'  Salah blokir (FP)     : {fp:,}')
print(f'\n  --- Dampak Finansial ---')
print(f'  Uang diselamatkan     : Rp {total_saved:>15,.0f} (fraud yang tertangkap)')
print(f'  Kerugian fraud lolos  : Rp {total_loss_fn:>15,.0f} (fraud yang tidak terdeteksi)')
print(f'  Biaya salah blokir    : Rp {total_loss_fp:>15,.0f} (kompensasi user)')
print(f'  -----------------------------------------')
net = total_saved - total_loss_fn - total_loss_fp
print(f'  NET BENEFIT           : Rp {net:>15,.0f}')
print(f'\n  Tanpa model AI, semua fraud ({tp+fn:,}) akan lolos:')
print(f'  Potensi kerugian total: Rp {(tp+fn) * cost_false_negative:>15,.0f}')
print(f'  Model mengurangi kerugian sebesar {tp/(tp+fn)*100:.1f}%!')

print('\n--- Script selesai. Semua figur tersimpan di folder output/ ---')
