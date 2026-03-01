"""
Pertemuan 6: Klasifikasi Gambar Makanan Indonesia
Mengajarkan AI Mengenali Nasi Goreng, Rendang, Sate & Lainnya

Mata Kuliah: Machine Learning & Artificial Intelligence
Program Studi: Bisnis Digital - Fakultas Ekonomi dan Bisnis

Standalone script converted from Jupyter notebook.
"""

# =============================================
# Agg backend MUST be set before any other matplotlib import
# =============================================
import matplotlib
matplotlib.use('Agg')

import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'       # Disable oneDNN to prevent CPU instability
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'         # Reduce TF logging noise
os.chdir(r'C:\Users\MyPC PRO\Documents\ml_tutorial')

# Create output directory for saved figures
os.makedirs('output', exist_ok=True)

# =============================================
# 1. Setup
# =============================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
import warnings
warnings.filterwarnings('ignore')

# Limit TF memory usage on CPU to prevent segfaults
tf.config.threading.set_inter_op_parallelism_threads(1)
tf.config.threading.set_intra_op_parallelism_threads(2)

plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 12

# Cek GPU
print(f'TensorFlow version: {tf.__version__}')
gpu = tf.config.list_physical_devices('GPU')
if gpu:
    print(f'GPU tersedia: {gpu[0].name}')
else:
    print('GPU tidak terdeteksi! Training akan berjalan di CPU (lebih lambat).')

print('\nSemua library berhasil di-import!')

# Figure counter for saved plots
fig_counter = 0

def save_figure():
    """Save current figure and increment counter."""
    global fig_counter
    fig_counter += 1
    plt.savefig(f'output/p6_fig{fig_counter}.png', dpi=100, bbox_inches='tight')
    plt.close()
    print(f'  [Figure saved to output/p6_fig{fig_counter}.png]')

# =============================================
# 2. Dataset Makanan Indonesia
# =============================================
DATA_DIR = 'datasets/padangfood'

# Jelajahi struktur folder
print('\n=== STRUKTUR DATASET ===')
for root, dirs, files in os.walk(DATA_DIR):
    level = root.replace(DATA_DIR, '').count(os.sep)
    indent = '  ' * level
    image_count = len([f for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
    if image_count > 0 or dirs:
        folder_name = os.path.basename(root)
        print(f'{indent}{folder_name}/ ({image_count} gambar)' if image_count else f'{indent}{folder_name}/')
    if level >= 2:
        break

# Temukan folder yang berisi subfolder kategori makanan
def find_image_root(base_dir):
    """Cari folder yang berisi subfolder kategori gambar."""
    for root, dirs, files in os.walk(base_dir):
        # Cek apakah subfolder berisi gambar
        has_image_subdirs = False
        for d in dirs:
            subdir_path = os.path.join(root, d)
            images = [f for f in os.listdir(subdir_path)
                      if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
            if len(images) > 5:
                has_image_subdirs = True
                break
        if has_image_subdirs:
            return root
    return base_dir

IMAGE_DIR = find_image_root(DATA_DIR)
print(f'\nFolder gambar: {IMAGE_DIR}')

# List semua kategori makanan
categories = sorted([d for d in os.listdir(IMAGE_DIR)
                     if os.path.isdir(os.path.join(IMAGE_DIR, d))])

print(f'\n=== KATEGORI MAKANAN ({len(categories)} jenis) ===')
for i, cat in enumerate(categories, 1):
    n_images = len([f for f in os.listdir(os.path.join(IMAGE_DIR, cat))
                    if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
    print(f'  {i:2d}. {cat:20s} : {n_images} gambar')

# =============================================
# 3. Visualisasi Sample Gambar
# =============================================
from tensorflow.keras.preprocessing.image import load_img

n_cats = min(len(categories), 10)
fig, axes = plt.subplots(2, min(5, n_cats), figsize=(4 * min(5, n_cats), 8))
axes_flat = axes.flatten() if n_cats > 1 else [axes]

for idx, cat in enumerate(categories[:n_cats]):
    cat_dir = os.path.join(IMAGE_DIR, cat)
    images = [f for f in os.listdir(cat_dir)
              if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
    if images:
        img_path = os.path.join(cat_dir, images[0])
        img = load_img(img_path, target_size=(224, 224))
        axes_flat[idx].imshow(img)
        axes_flat[idx].set_title(cat, fontweight='bold', fontsize=11)
        axes_flat[idx].axis('off')

# Sembunyikan axes kosong
for idx in range(n_cats, len(axes_flat)):
    axes_flat[idx].axis('off')

plt.suptitle('Contoh Gambar Makanan Indonesia per Kategori',
             fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
save_figure()

# =============================================
# 4. Persiapan Data untuk Deep Learning
# =============================================

# Parameter
IMG_SIZE = (224, 224)     # Ukuran input MobileNetV2
BATCH_SIZE = 16           # Reduced for CPU stability (original: 32)

# Data Generator dengan augmentasi
train_datagen = ImageDataGenerator(
    rescale=1./255,           # Normalize pixel 0-1
    validation_split=0.2,     # 20% untuk validasi
    rotation_range=20,        # Rotasi random 20 derajat
    width_shift_range=0.2,    # Geser horizontal
    height_shift_range=0.2,   # Geser vertikal
    horizontal_flip=True,     # Flip horizontal
    zoom_range=0.2            # Zoom random
)

val_datagen = ImageDataGenerator(
    rescale=1./255,           # Validasi: hanya normalize, tanpa augmentasi
    validation_split=0.2
)

# Training set
train_generator = train_datagen.flow_from_directory(
    IMAGE_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    shuffle=True
)

# Validation set
val_generator = val_datagen.flow_from_directory(
    IMAGE_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

# Info
NUM_CLASSES = len(train_generator.class_indices)
class_names = list(train_generator.class_indices.keys())

print(f'\nTraining   : {train_generator.samples} gambar')
print(f'Validation : {val_generator.samples} gambar')
print(f'Kelas      : {NUM_CLASSES} kategori')
print(f'Kategori   : {class_names}')

# Visualisasi batch gambar training (dengan augmentasi)
images, labels = next(train_generator)

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
for i, ax in enumerate(axes.flatten()):
    if i < len(images):
        ax.imshow(images[i])
        label_idx = np.argmax(labels[i])
        ax.set_title(class_names[label_idx], fontweight='bold')
        ax.axis('off')

plt.suptitle('Contoh Batch Training (dengan Augmentasi)',
             fontsize=14, fontweight='bold')
plt.tight_layout()
save_figure()

print('Perhatikan: beberapa gambar ter-flip, ter-zoom, atau ter-rotate.')
print('Ini membantu model belajar mengenali makanan dari berbagai sudut!')

# =============================================
# 5. Transfer Learning dengan MobileNetV2
# =============================================

# 1. Muat MobileNetV2 (tanpa layer teratas)
base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,         # Buang layer klasifikasi asli
    weights='imagenet'         # Gunakan bobot dari ImageNet
)

# 2. Freeze base model (jangan ubah bobot yang sudah dipelajari)
base_model.trainable = False

# 3. Tambahkan layer klasifikasi kita sendiri
model = keras.Sequential([
    base_model,                                          # MobileNetV2 sebagai feature extractor
    layers.GlobalAveragePooling2D(),                     # Rata-rata fitur
    layers.Dropout(0.3),                                 # Dropout untuk mencegah overfitting
    layers.Dense(128, activation='relu'),                # Hidden layer
    layers.Dropout(0.2),
    layers.Dense(NUM_CLASSES, activation='softmax')      # Output: probabilitas setiap kategori
])

# 4. Compile model
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Ringkasan model
print(f'\nTotal parameter     : {model.count_params():,}')
print(f'Parameter trainable : {sum(p.numpy().size for p in model.trainable_weights):,}')
print(f'Parameter frozen    : {sum(p.numpy().size for p in model.non_trainable_weights):,}')
print(f'\nHanya {sum(p.numpy().size for p in model.trainable_weights):,} parameter yang perlu dilatih!')
print(f'Sisanya sudah "pintar" dari ImageNet.')

# =============================================
# TRAINING MODEL
# =============================================

EPOCHS = 2  # Reduced for CPU stability (original: 10)

print(f'\nTraining {EPOCHS} epochs...')
print(f'Setiap epoch = model melihat SEMUA gambar training sekali\n')

history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=val_generator,
    verbose=1
)

print(f'\nTraining selesai!')
print(f'Akurasi training  : {history.history["accuracy"][-1]*100:.1f}%')
print(f'Akurasi validasi  : {history.history["val_accuracy"][-1]*100:.1f}%')

# Visualisasi training progress
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Accuracy
axes[0].plot(history.history['accuracy'], 'b-o', label='Training', linewidth=2)
axes[0].plot(history.history['val_accuracy'], 'r-o', label='Validation', linewidth=2)
axes[0].set_title('Akurasi per Epoch', fontweight='bold', fontsize=13)
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Akurasi')
axes[0].legend(fontsize=11)
axes[0].grid(True, alpha=0.3)

# Loss
axes[1].plot(history.history['loss'], 'b-o', label='Training', linewidth=2)
axes[1].plot(history.history['val_loss'], 'r-o', label='Validation', linewidth=2)
axes[1].set_title('Loss per Epoch', fontweight='bold', fontsize=13)
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].legend(fontsize=11)
axes[1].grid(True, alpha=0.3)

plt.suptitle('Training Progress', fontsize=15, fontweight='bold')
plt.tight_layout()
save_figure()

print('Idealnya: akurasi naik dan loss turun setiap epoch.')
print('Jika val_loss naik sementara train_loss turun = OVERFITTING!')

# =============================================
# 6. Evaluasi Model
# =============================================

# Evaluasi pada validation set
val_generator.reset()
y_pred_prob = model.predict(val_generator)
y_pred = np.argmax(y_pred_prob, axis=1)
y_true = val_generator.classes

# Accuracy keseluruhan
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

acc = accuracy_score(y_true, y_pred)
print(f'\nAkurasi keseluruhan: {acc*100:.1f}%\n')

# Report per kategori
print('=== CLASSIFICATION REPORT ===')
print(classification_report(y_true, y_pred, target_names=class_names))

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(max(8, NUM_CLASSES), max(6, NUM_CLASSES * 0.8)))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names,
            linewidths=1, linecolor='white')
plt.title('Confusion Matrix: Prediksi vs Aktual', fontweight='bold', fontsize=14)
plt.xlabel('Prediksi Model')
plt.ylabel('Label Sebenarnya')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
save_figure()

print('Diagonal = prediksi benar. Semakin gelap = semakin banyak.')
print('Off-diagonal = kesalahan model. Perhatikan mana yang sering tertukar!')

# =============================================
# 7. Demo: Prediksi Gambar Makanan!
# =============================================

# Tampilkan prediksi pada gambar validasi
val_generator.reset()
images, labels = next(val_generator)

predictions = model.predict(images, verbose=0)

fig, axes = plt.subplots(3, 4, figsize=(18, 14))
for i, ax in enumerate(axes.flatten()):
    if i < len(images):
        ax.imshow(images[i])

        pred_idx = np.argmax(predictions[i])
        true_idx = np.argmax(labels[i])
        pred_name = class_names[pred_idx]
        true_name = class_names[true_idx]
        confidence = predictions[i][pred_idx] * 100

        # Warna hijau jika benar, merah jika salah
        color = 'green' if pred_idx == true_idx else 'red'
        status = 'BENAR' if pred_idx == true_idx else 'SALAH'

        ax.set_title(f'Prediksi: {pred_name} ({confidence:.0f}%)\n'
                     f'Asli: {true_name} [{status}]',
                     fontweight='bold', fontsize=10, color=color)
        ax.axis('off')

plt.suptitle('Demo Prediksi: Model Mengenali Makanan Indonesia!',
             fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
save_figure()

# =============================================
# SELESAI
# =============================================
print('\n' + '=' * 60)
print('SCRIPT SELESAI!')
print(f'Total {fig_counter} figure disimpan di folder output/')
print('=' * 60)
