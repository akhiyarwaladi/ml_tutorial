import matplotlib
matplotlib.use('Agg')

import os
os.chdir(r'C:\Users\MyPC PRO\Documents\ml_tutorial')
os.makedirs('output', exist_ok=True)

# =============================================================
# Pertemuan 4: Forecasting Penjualan
# Prediksi Demand untuk Perencanaan Stok & Bisnis
# =============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (14, 6)
plt.rcParams['font.size'] = 12

print('Library berhasil di-import!')

# -----------------------------------------------------------
# 2. Dataset
# -----------------------------------------------------------
# The Kaggle retail dataset only has 5 rows which is too small
# for time-series forecasting, so we go straight to synthetic
# data generation.
DATASET_SOURCE = 'synthetic'
print('Menggunakan data sintetis realistis...')

# ============================================================
# DATA SINTETIS: Penjualan harian toko online 2022-2024
# Mensimulasikan pola bisnis Indonesia yang realistis
# ============================================================
np.random.seed(42)

dates = pd.date_range(start='2022-01-01', end='2024-12-31', freq='D')
n = len(dates)

# Base sales dengan trend naik (bisnis bertumbuh)
trend = np.linspace(500, 900, n)

# Pola mingguan: weekend lebih ramai
weekly = np.array([dates[i].weekday() for i in range(n)])
weekly_effect = np.where(weekly >= 5, 80, 0)  # Weekend bonus

# Pola bulanan: gajian (tanggal 25-5 lebih ramai)
day_of_month = np.array([d.day for d in dates])
gajian_effect = np.where((day_of_month >= 25) | (day_of_month <= 5), 60, 0)

# Event Indonesia
event_effect = np.zeros(n)
for i, d in enumerate(dates):
    # Ramadhan (simulasi: April setiap tahun, puncak di minggu ke-3)
    if d.month == 4:
        event_effect[i] += 150
    # Harbolnas 12.12
    if d.month == 12 and d.day >= 10 and d.day <= 14:
        event_effect[i] += 300
    # Harbolnas 11.11
    if d.month == 11 and d.day >= 9 and d.day <= 13:
        event_effect[i] += 250
    # Harbolnas tanggal kembar lainnya
    if d.month == d.day and d.day <= 10:
        event_effect[i] += 100
    # Natal & Tahun Baru
    if d.month == 12 and d.day >= 20:
        event_effect[i] += 120
    # Lebaran (simulasi: awal Mei)
    if d.month == 5 and d.day <= 7:
        event_effect[i] += 200

# Noise (variasi acak harian)
noise = np.random.normal(0, 50, n)

# Total penjualan
sales = trend + weekly_effect + gajian_effect + event_effect + noise
sales = np.maximum(sales, 100)  # Minimum 100

df = pd.DataFrame({
    'tanggal': dates,
    'penjualan': sales.astype(int),
    'hari': [d.strftime('%A') for d in dates],
    'bulan': [d.month for d in dates],
    'tahun': [d.year for d in dates]
})

print(f'Data sintetis dibuat: {len(df)} hari ({dates[0].date()} - {dates[-1].date()})')

print(f'\nData siap: {len(df)} baris')
print(df.head())

# -----------------------------------------------------------
# 3. Exploratory Data Analysis
# -----------------------------------------------------------

# Visualisasi keseluruhan penjualan
plt.figure(figsize=(16, 6))
plt.plot(df['tanggal'], df['penjualan'], linewidth=0.8, color='steelblue', alpha=0.7)

# Moving average 30 hari (untuk melihat trend)
df['ma_30'] = df['penjualan'].rolling(window=30).mean()
plt.plot(df['tanggal'], df['ma_30'], linewidth=2, color='red', label='Moving Average 30 hari')

plt.title('Penjualan Harian Toko Online Indonesia', fontweight='bold', fontsize=14)
plt.xlabel('Tanggal')
plt.ylabel('Penjualan (unit)')
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('output/p4_fig1.png', dpi=100, bbox_inches='tight'); plt.close()

print('Garis merah = trend. Perhatikan pola spike saat event (Harbolnas, Ramadhan)!')

# Penjualan per bulan
df['bulan_tahun'] = df['tanggal'].dt.to_period('M')
monthly = df.groupby('bulan_tahun')['penjualan'].sum()

plt.figure(figsize=(16, 6))
monthly.plot(kind='bar', color='steelblue', edgecolor='white', alpha=0.8)
plt.title('Total Penjualan per Bulan', fontweight='bold', fontsize=14)
plt.xlabel('Bulan')
plt.ylabel('Total Penjualan')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('output/p4_fig2.png', dpi=100, bbox_inches='tight'); plt.close()

# Pola mingguan: hari apa paling ramai?
day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
df['nama_hari'] = df['tanggal'].dt.day_name()

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Bar chart rata-rata per hari
daily_avg = df.groupby('nama_hari')['penjualan'].mean().reindex(day_order)
colors_day = ['#3498db'] * 5 + ['#e74c3c'] * 2  # Weekend merah
axes[0].bar(daily_avg.index, daily_avg.values, color=colors_day, edgecolor='white')
axes[0].set_title('Rata-rata Penjualan per Hari', fontweight='bold')
axes[0].set_ylabel('Penjualan')
axes[0].tick_params(axis='x', rotation=45)

# Penjualan per bulan (rata-rata)
monthly_avg = df.groupby(df['tanggal'].dt.month)['penjualan'].mean()
colors_month = sns.color_palette('viridis', 12)
axes[1].bar(monthly_avg.index, monthly_avg.values, color=colors_month, edgecolor='white')
axes[1].set_title('Rata-rata Penjualan per Bulan', fontweight='bold')
axes[1].set_xlabel('Bulan')
axes[1].set_xticks(range(1, 13))
axes[1].set_xticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'Mei', 'Jun',
                          'Jul', 'Ags', 'Sep', 'Okt', 'Nov', 'Des'])

plt.tight_layout()
plt.savefig('output/p4_fig3.png', dpi=100, bbox_inches='tight'); plt.close()

print('Perhatikan: Weekend lebih ramai. Bulan November-Desember puncak (Harbolnas)!')

# -----------------------------------------------------------
# 4. Time Series Decomposition
# -----------------------------------------------------------

from statsmodels.tsa.seasonal import seasonal_decompose

# Siapkan data untuk decomposition
ts_data = df.set_index('tanggal')['penjualan'].asfreq('D')
ts_data = ts_data.ffill()

# Decompose!
decomposition = seasonal_decompose(ts_data, model='additive', period=30)

fig, axes = plt.subplots(4, 1, figsize=(16, 14))

decomposition.observed.plot(ax=axes[0], color='steelblue', linewidth=0.8)
axes[0].set_title('Data Asli (Observed)', fontweight='bold')
axes[0].set_ylabel('Penjualan')

decomposition.trend.plot(ax=axes[1], color='red', linewidth=2)
axes[1].set_title('Trend (Arah Jangka Panjang)', fontweight='bold')
axes[1].set_ylabel('Penjualan')

decomposition.seasonal.plot(ax=axes[2], color='green', linewidth=0.8)
axes[2].set_title('Seasonality (Pola Berulang)', fontweight='bold')
axes[2].set_ylabel('Penjualan')

decomposition.resid.plot(ax=axes[3], color='purple', linewidth=0.8)
axes[3].set_title('Residual (Noise / Anomali)', fontweight='bold')
axes[3].set_ylabel('Penjualan')

plt.tight_layout()
plt.savefig('output/p4_fig4.png', dpi=100, bbox_inches='tight'); plt.close()

print('Trend NAIK = bisnis bertumbuh. Seasonal = pola berulang setiap bulan.')

# -----------------------------------------------------------
# 5. Forecasting dengan Facebook Prophet
# -----------------------------------------------------------

from prophet import Prophet

# Prophet membutuhkan kolom 'ds' (tanggal) dan 'y' (nilai)
df_prophet = df[['tanggal', 'penjualan']].copy()
df_prophet.columns = ['ds', 'y']  # Rename sesuai format Prophet

# Pisahkan data training dan testing
# Training: semua kecuali 60 hari terakhir
# Testing: 60 hari terakhir (untuk evaluasi akurasi)
FORECAST_DAYS = 60

train = df_prophet.iloc[:-FORECAST_DAYS]
test = df_prophet.iloc[-FORECAST_DAYS:]

print(f'Training : {len(train)} hari ({train["ds"].min().date()} - {train["ds"].max().date()})')
print(f'Testing  : {len(test)} hari ({test["ds"].min().date()} - {test["ds"].max().date()})')

# Definisikan hari-hari besar Indonesia
indonesia_holidays = pd.DataFrame({
    'holiday': ['harbolnas_1212'] * 3 + ['harbolnas_1111'] * 3 +
               ['ramadhan'] * 3 + ['lebaran'] * 3 + ['natal'] * 3,
    'ds': pd.to_datetime([
        # Harbolnas 12.12
        '2022-12-12', '2023-12-12', '2024-12-12',
        # Harbolnas 11.11
        '2022-11-11', '2023-11-11', '2024-11-11',
        # Ramadhan (perkiraan)
        '2022-04-01', '2023-03-23', '2024-03-12',
        # Lebaran (perkiraan)
        '2022-05-02', '2023-04-22', '2024-04-10',
        # Natal
        '2022-12-25', '2023-12-25', '2024-12-25'
    ]),
    'lower_window': [-3] * 3 + [-2] * 3 + [-15] * 3 + [-3] * 3 + [-3] * 3,
    'upper_window': [3] * 3 + [2] * 3 + [15] * 3 + [5] * 3 + [3] * 3
})

print('Hari besar Indonesia yang ditambahkan:')
print(indonesia_holidays['holiday'].value_counts().to_string())

# Buat dan latih model Prophet
model_prophet = Prophet(
    holidays=indonesia_holidays,
    yearly_seasonality=True,
    weekly_seasonality=True,
    daily_seasonality=False,
    changepoint_prior_scale=0.05
)

model_prophet.fit(train)
print('Model Prophet berhasil dilatih!')

# Prediksi 90 hari ke depan (termasuk 60 hari test + 30 hari masa depan)
FUTURE_DAYS = FORECAST_DAYS + 30

future = model_prophet.make_future_dataframe(periods=FUTURE_DAYS)
forecast = model_prophet.predict(future)

# Plot hasil forecast
fig, ax = plt.subplots(figsize=(16, 7))

# Data aktual
ax.plot(df_prophet['ds'], df_prophet['y'], 'b.', alpha=0.3, markersize=2, label='Data Aktual')

# Forecast
ax.plot(forecast['ds'], forecast['yhat'], 'r-', linewidth=1.5, label='Prediksi Prophet')
ax.fill_between(forecast['ds'], forecast['yhat_lower'], forecast['yhat_upper'],
                alpha=0.15, color='red', label='Confidence Interval')

# Garis pemisah train/test
ax.axvline(train['ds'].max(), color='green', linestyle='--', linewidth=2, label='Batas Training/Forecast')

ax.set_title('Forecasting Penjualan dengan Facebook Prophet', fontweight='bold', fontsize=14)
ax.set_xlabel('Tanggal')
ax.set_ylabel('Penjualan (unit)')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('output/p4_fig5.png', dpi=100, bbox_inches='tight'); plt.close()

print('Area merah muda = confidence interval (ketidakpastian prediksi)')

# Komponen forecast: trend, weekly, yearly, holiday effect
fig = model_prophet.plot_components(forecast)
plt.suptitle('Komponen Forecast Prophet', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('output/p4_fig6.png', dpi=100, bbox_inches='tight'); plt.close()

print('Perhatikan:')
print('- Trend: arah jangka panjang penjualan')
print('- Weekly: hari apa paling ramai?')
print('- Yearly: bulan apa paling tinggi penjualannya?')
print('- Holidays: efek Harbolnas, Ramadhan, dll')

# -----------------------------------------------------------
# 6. Evaluasi Akurasi Forecast
# -----------------------------------------------------------

# Evaluasi forecast vs data aktual (60 hari terakhir)
forecast_test = forecast[forecast['ds'].isin(test['ds'])]
y_actual = test['y'].values
y_predicted = forecast_test['yhat'].values[:len(y_actual)]

mae = mean_absolute_error(y_actual, y_predicted)
rmse = np.sqrt(mean_squared_error(y_actual, y_predicted))
mape = np.mean(np.abs((y_actual - y_predicted) / y_actual)) * 100

print('=' * 50)
print('EVALUASI AKURASI FORECAST')
print('=' * 50)
print(f'MAE  (Mean Absolute Error)  : {mae:.1f} unit')
print(f'RMSE (Root Mean Squared Err): {rmse:.1f} unit')
print(f'MAPE (Mean Abs % Error)     : {mape:.1f}%')
print()
if mape < 10:
    print(f'MAPE {mape:.1f}% -> Forecast SANGAT BAIK (error < 10%)')
elif mape < 20:
    print(f'MAPE {mape:.1f}% -> Forecast BAIK (error < 20%)')
else:
    print(f'MAPE {mape:.1f}% -> Forecast CUKUP (error > 20%, perlu improvement)')

# Visualisasi: Actual vs Predicted untuk periode test
plt.figure(figsize=(14, 6))
plt.plot(test['ds'].values, y_actual, 'b-o', markersize=3, linewidth=1, label='Aktual', alpha=0.8)
plt.plot(test['ds'].values, y_predicted, 'r-o', markersize=3, linewidth=1, label='Prediksi', alpha=0.8)
plt.fill_between(test['ds'].values,
                 forecast_test['yhat_lower'].values[:len(y_actual)],
                 forecast_test['yhat_upper'].values[:len(y_actual)],
                 alpha=0.15, color='red')
plt.title(f'Aktual vs Prediksi ({FORECAST_DAYS} Hari Terakhir) - MAPE: {mape:.1f}%',
          fontweight='bold', fontsize=14)
plt.xlabel('Tanggal')
plt.ylabel('Penjualan (unit)')
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('output/p4_fig7.png', dpi=100, bbox_inches='tight'); plt.close()

# -----------------------------------------------------------
# 7. Keputusan Bisnis: Rekomendasi Stok
# -----------------------------------------------------------

# Forecast 30 hari ke depan (masa depan sebenarnya)
future_30 = forecast[forecast['ds'] > df_prophet['ds'].max()].head(30)

print('=' * 60)
print('FORECAST 30 HARI KE DEPAN - REKOMENDASI STOK')
print('=' * 60)
print(f"\nPeriode: {future_30['ds'].min().date()} - {future_30['ds'].max().date()}")
print(f"\nPrediksi penjualan:")
print(f"  Total 30 hari    : {future_30['yhat'].sum():,.0f} unit")
print(f"  Rata-rata/hari   : {future_30['yhat'].mean():,.0f} unit")
print(f"  Hari paling ramai: {future_30['yhat'].max():,.0f} unit")
print(f"  Hari paling sepi : {future_30['yhat'].min():,.0f} unit")

# Rekomendasi stok dengan safety buffer
safety_buffer = 1.2  # 20% buffer
stok_rekomendasi = future_30['yhat_upper'].sum() * safety_buffer

print(f"\n--- REKOMENDASI ---")
print(f"  Stok minimum     : {future_30['yhat'].sum():,.0f} unit")
print(f"  Stok aman (upper): {future_30['yhat_upper'].sum():,.0f} unit")
print(f"  Stok recommended : {stok_rekomendasi:,.0f} unit (+20% safety buffer)")

# Visualisasi
plt.figure(figsize=(14, 6))
plt.bar(future_30['ds'], future_30['yhat'], color='steelblue',
        edgecolor='white', alpha=0.8, label='Prediksi')
plt.fill_between(future_30['ds'], future_30['yhat_lower'],
                 future_30['yhat_upper'], alpha=0.2, color='orange', label='Range Ketidakpastian')
plt.axhline(future_30['yhat'].mean(), color='red', linestyle='--',
            label=f"Rata-rata: {future_30['yhat'].mean():,.0f}")
plt.title('Forecast Penjualan 30 Hari ke Depan', fontweight='bold', fontsize=14)
plt.xlabel('Tanggal')
plt.ylabel('Prediksi Penjualan (unit)')
plt.legend(fontsize=11)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('output/p4_fig8.png', dpi=100, bbox_inches='tight'); plt.close()

print('\nScript selesai. Semua figure tersimpan di folder output/')
