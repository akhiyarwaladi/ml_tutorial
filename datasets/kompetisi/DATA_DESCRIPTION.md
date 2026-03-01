## Deskripsi

Dataset ini berisi informasi properti rumah di kota Ames, Iowa, USA. Tugas kalian adalah memprediksi harga jual rumah (`SalePrice`) berdasarkan 79 fitur yang menjelaskan berbagai aspek properti — mulai dari luas tanah, jumlah kamar, kualitas bangunan, hingga kondisi garasi dan halaman.

Dataset diadaptasi dari [Ames Housing dataset](http://jse.amstat.org/v19n3/decock.pdf) oleh Dean De Cock.

**Metrik evaluasi: Root Mean Squared Logarithmic Error (RMSLE)** — semakin kecil semakin baik.

## File descriptions

- **train.csv** - data training yang berisi 80 fitur beserta kolom target `SalePrice`
- **test.csv** - data test yang berisi 80 fitur TANPA kolom `SalePrice` (ini yang harus kalian prediksi)
- **sample_submission.csv** - contoh format submission dari baseline model sederhana

## Format Submission

File submission harus berupa CSV dengan tepat 2 kolom:

```
Id,SalePrice
1023,200000
1024,150000
1025,180000
...
```

Lihat `sample_submission.csv` sebagai referensi.

## Data fields

- `Id` - ID unik setiap rumah
- `SalePrice` - harga jual rumah dalam USD. **Ini adalah target yang harus kalian prediksi.**
- `MSSubClass` - tipe bangunan (contoh: 20 = 1-Story 1946 & Newer, 60 = 2-Story 1946 & Newer)
- `MSZoning` - klasifikasi zonasi (RL = Residential Low Density, RM = Residential Medium Density, C = Commercial)
- `LotFrontage` - panjang jalan yang terhubung ke properti (feet)
- `LotArea` - luas tanah (square feet)
- `Street` - tipe akses jalan (Grvl = Gravel, Pave = Paved)
- `Alley` - tipe akses gang (Grvl = Gravel, Pave = Paved, NA = Tidak ada)
- `LotShape` - bentuk properti (Reg = Regular, IR1/IR2/IR3 = Irregular)
- `LandContour` - kontur tanah (Lvl = Datar, Bnk = Berundak, HLS = Miring, Low = Cekungan)
- `Utilities` - jenis utilitas tersedia
- `LotConfig` - konfigurasi lahan (Inside, Corner, CulDSac, FR2, FR3)
- `LandSlope` - kemiringan properti (Gtl = Landai, Mod = Sedang, Sev = Curam)
- `Neighborhood` - lokasi dalam kota Ames (25 neighborhood berbeda)
- `Condition1` - kedekatan dengan jalan utama atau rel kereta
- `Condition2` - kedekatan dengan jalan utama atau rel kereta (jika ada lebih dari satu)
- `BldgType` - tipe bangunan (1Fam = Single-family, Duplx = Duplex, TwnhsE/TwnhsI = Townhouse)
- `HouseStyle` - gaya rumah (1Story, 2Story, 1.5Fin, SFoyer, SLvl, dll.)
- `OverallQual` - kualitas material dan finishing keseluruhan (skala 1-10, 10 = Very Excellent)
- `OverallCond` - rating kondisi keseluruhan (skala 1-10)
- `YearBuilt` - tahun pembangunan
- `YearRemodAdd` - tahun renovasi (sama dengan YearBuilt jika tidak pernah direnovasi)
- `RoofStyle` - gaya atap (Gable, Hip, Flat, Gambrel, Mansard, Shed)
- `RoofMatl` - material atap
- `Exterior1st` - material eksterior rumah
- `Exterior2nd` - material eksterior rumah (jika lebih dari satu)
- `MasVnrType` - tipe masonry veneer (BrkFace, Stone, BrkCmn, None)
- `MasVnrArea` - luas masonry veneer (square feet)
- `ExterQual` - kualitas material eksterior (Ex = Excellent, Gd = Good, TA = Average, Fa = Fair, Po = Poor)
- `ExterCond` - kondisi material eksterior saat ini (Ex, Gd, TA, Fa, Po)
- `Foundation` - tipe fondasi (PConc = Poured Concrete, CBlock, BrkTil, Slab, Stone, Wood)
- `BsmtQual` - tinggi basement (Ex = 100+ inches, Gd = 90-99, TA = 80-89, Fa = 70-79, NA = No Basement)
- `BsmtCond` - kondisi umum basement
- `BsmtExposure` - walkout atau garden level basement walls (Gd, Av, Mn, No, NA)
- `BsmtFinType1` - kualitas area basement yang sudah finished (GLQ = Good Living Quarters, ALQ, BLQ, Rec, LwQ, Unf, NA)
- `BsmtFinSF1` - luas finished tipe 1 (square feet)
- `BsmtFinType2` - kualitas area finished kedua (jika ada)
- `BsmtFinSF2` - luas finished tipe 2 (square feet)
- `BsmtUnfSF` - luas basement yang belum finished (square feet)
- `TotalBsmtSF` - total luas basement (square feet)
- `Heating` - tipe pemanas (GasA = Gas forced warm air, GasW = Gas hot water, dll.)
- `HeatingQC` - kualitas dan kondisi pemanas (Ex, Gd, TA, Fa, Po)
- `CentralAir` - AC sentral (Y = Yes, N = No)
- `Electrical` - sistem kelistrikan (SBrkr = Standard Circuit Breakers, FuseA, FuseF, FuseP)
- `1stFlrSF` - luas lantai 1 (square feet)
- `2ndFlrSF` - luas lantai 2 (square feet)
- `LowQualFinSF` - luas area kualitas rendah, semua lantai (square feet)
- `GrLivArea` - luas area tinggal above grade / di atas tanah (square feet)
- `BsmtFullBath` - jumlah full bathroom di basement
- `BsmtHalfBath` - jumlah half bathroom di basement
- `FullBath` - jumlah full bathroom above grade
- `HalfBath` - jumlah half bathroom above grade
- `BedroomAbvGr` - jumlah kamar tidur di atas basement
- `KitchenAbvGr` - jumlah dapur
- `KitchenQual` - kualitas dapur (Ex, Gd, TA, Fa, Po)
- `TotRmsAbvGrd` - total ruangan above grade (tidak termasuk kamar mandi)
- `Functional` - rating fungsionalitas rumah (Typ = Typical, Min1/Min2 = Minor Deductions, Mod, Maj1/Maj2, Sev, Sal)
- `Fireplaces` - jumlah perapian
- `FireplaceQu` - kualitas perapian (Ex, Gd, TA, Fa, Po, NA = No Fireplace)
- `GarageType` - lokasi garasi (Attchd = Attached, Detchd = Detached, BuiltIn, Basment, CarPort, NA = No Garage)
- `GarageYrBlt` - tahun garasi dibangun
- `GarageFinish` - interior finish garasi (Fin = Finished, RFn = Rough Finished, Unf = Unfinished, NA)
- `GarageCars` - kapasitas garasi (jumlah mobil)
- `GarageArea` - luas garasi (square feet)
- `GarageQual` - kualitas garasi (Ex, Gd, TA, Fa, Po, NA)
- `GarageCond` - kondisi garasi (Ex, Gd, TA, Fa, Po, NA)
- `PavedDrive` - jalan masuk beraspal (Y = Paved, P = Partial, N = Dirt/Gravel)
- `WoodDeckSF` - luas wood deck (square feet)
- `OpenPorchSF` - luas open porch (square feet)
- `EnclosedPorch` - luas enclosed porch (square feet)
- `3SsnPorch` - luas three season porch (square feet)
- `ScreenPorch` - luas screen porch (square feet)
- `PoolArea` - luas kolam renang (square feet)
- `PoolQC` - kualitas kolam renang (Ex, Gd, TA, Fa, NA = No Pool)
- `Fence` - kualitas pagar (GdPrv = Good Privacy, MnPrv = Minimum Privacy, GdWo = Good Wood, MnWw = Minimum Wood/Wire, NA = No Fence)
- `MiscFeature` - fitur lain yang tidak tercakup di kategori lain (Shed, Gar2, TenC = Tennis Court, dll.)
- `MiscVal` - nilai fitur miscellaneous (USD)
- `MoSold` - bulan terjual (1-12)
- `YrSold` - tahun terjual
- `SaleType` - tipe penjualan (WD = Warranty Deed, New = Baru dibangun, COD = Court Officer Deed, dll.)
- `SaleCondition` - kondisi penjualan (Normal, Abnorml = Abnormal Sale, Partial = Belum selesai, Family, dll.)

## Singkatan Umum

| Singkatan | Arti |
|-----------|------|
| SF | Square Feet (satuan luas) |
| Bsmt | Basement |
| Ex | Excellent |
| Gd | Good |
| TA | Typical/Average |
| Fa | Fair |
| Po | Poor |
| NA | Not Available / Tidak ada |
| Qual | Quality |
| Cond | Condition |

## Tips

- Dataset memiliki **campuran fitur numerik dan kategorikal**. Perhatikan cara menangani keduanya.
- Beberapa kolom memiliki **missing values (NA)** — ini bisa berarti "tidak ada" (contoh: NA di Alley = tidak ada gang), bukan data yang hilang.
- Fitur seperti `OverallQual`, `GrLivArea`, `GarageCars`, dan `TotalBsmtSF` biasanya berkorelasi tinggi dengan `SalePrice`.
- Gunakan **standardisasi** (StandardScaler) sebelum menerapkan PCA.
