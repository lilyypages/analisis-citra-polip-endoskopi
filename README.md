# Biomedical Image Processing: Polyp Segmentation and Feature Extraction

**Digital Image Processing | Kvasir-SEG Dataset | Python**

## 1. Project Overview

Proyek ini merupakan implementasi pengolahan citra digital pada citra endoskopi untuk melakukan segmentasi area polip dan ekstraksi fitur geometris menggunakan dataset **Kvasir-SEG**.

Fokus utama proyek adalah mengeksplorasi dan membandingkan beberapa pendekatan segmentasi berbasis pengolahan citra digital konvensional (non-machine learning), kemudian mengevaluasi hasil segmentasi menggunakan Ground Truth Mask.

Setelah memperoleh hasil segmentasi, dilakukan proses pembersihan mask dan ekstraksi fitur untuk mendapatkan informasi geometris dari objek polip, seperti luas, keliling, dimensi, kekompakan, dan karakteristik bentuk.

Proyek ini tidak menggunakan Machine Learning maupun Deep Learning. Seluruh proses segmentasi dilakukan menggunakan metode pengolahan citra digital, seperti thresholding, clustering, operasi morfologi, dan pemrosesan ruang warna.

## 2. Project Objectives

Tujuan dari proyek ini adalah:

1. Menerapkan tahapan preprocessing dan image enhancement pada citra endoskopi.
2. Mengidentifikasi dan mengatasi black border pada citra agar tidak mengganggu proses segmentasi.
3. Mengimplementasikan dan membandingkan beberapa pendekatan segmentasi citra polip.
4. Mengevaluasi hasil segmentasi menggunakan Ground Truth Mask.
5. Menentukan pendekatan segmentasi dengan hasil evaluasi terbaik.
6. Melakukan pembersihan mask untuk mempertahankan objek utama.
7. Mengekstraksi fitur geometris dari hasil segmentasi.
8. Menganalisis karakteristik bentuk dan ukuran objek polip berdasarkan hasil ekstraksi fitur.

## 3. Dataset

Dataset yang digunakan adalah **Kvasir-SEG: A Segmented Polyp Dataset for Computer Aided Gastrointestinal Disease Detection**.

- Dataset: Kvasir-SEG
- Source: https://datasets.simula.no/kvasir-seg/
- Image type: Gastrointestinal endoscopy images
- Object: Colorectal polyp
- Annotation: Ground Truth Segmentation Mask

Dataset menyediakan citra endoskopi dan pasangan mask yang menunjukkan area polip.

### Data Selection

Proses eksplorasi dan seleksi data dilakukan secara bertahap:

| Tahapan | Jumlah |
|---|---:|
| Citra yang diuji pada eksplorasi awal | 1.000 |
| Citra dengan hasil segmentasi yang dinilai baik | 200 |
| Citra yang dipilih untuk analisis lanjutan | 25 |

Sebanyak 25 citra dipilih secara manual berdasarkan pengamatan terhadap kualitas hasil segmentasi dan kesesuaian objek.

Sampel tersebut digunakan untuk pengujian, evaluasi metode segmentasi, serta ekstraksi fitur.

**Catatan:** Jumlah 25 citra merupakan sampel yang digunakan pada analisis lanjutan proyek, bukan keseluruhan jumlah citra dalam dataset Kvasir-SEG.

## 4. Methodology and Experiments

Proyek dilakukan melalui beberapa tahapan pengolahan citra digital.

### 4.1 Image Acquisition

Memuat citra endoskopi dan Ground Truth Mask dari dataset Kvasir-SEG.

Setiap citra dipasangkan dengan mask referensi untuk keperluan evaluasi hasil segmentasi.

### 4.2 Preprocessing

Tahapan preprocessing dilakukan untuk mempersiapkan citra sebelum proses segmentasi.

Proses yang dilakukan:

- Image Loading: membaca citra dan Ground Truth Mask.
- Image Resizing: menyesuaikan ukuran citra apabila diperlukan.
- RGB and Grayscale Conversion: mengubah representasi warna sesuai kebutuhan metode.
- Black Border Detection: mendeteksi area hitam pada bagian tepi citra.
- Valid Area Masking: membentuk area valid agar bagian hitam di luar area pengamatan tidak ikut diproses.

### 4.3 Image Enhancement and Noise Reduction

Beberapa proses peningkatan kualitas citra dan pengurangan noise dieksplorasi untuk memperoleh hasil segmentasi yang lebih baik.

Metode yang digunakan dalam eksperimen meliputi:

- Gaussian Blur: mengurangi noise dan variasi intensitas piksel.
- Histogram Equalization: meningkatkan distribusi kontras citra.
- Contrast Stretching: memperluas rentang intensitas piksel.

Penggunaan metode enhancement disesuaikan dengan kebutuhan dan hasil pengujian setiap pendekatan segmentasi.

### 4.4 Segmentation Experiments

Tiga pendekatan utama dieksplorasi dalam proses segmentasi.

#### Experiment 1 – Otsu Thresholding

Segmentasi menggunakan metode Otsu untuk menentukan nilai threshold secara otomatis berdasarkan distribusi histogram intensitas citra.

Tahapan:

1. Menggunakan citra grayscale.
2. Melakukan Gaussian Blur dengan kernel 5×5.
3. Menerapkan Otsu Thresholding pada valid area.
4. Melakukan Morphological Opening.
5. Melakukan Morphological Closing.
6. Melakukan inversi mask apabila diperlukan.
7. Menghilangkan pengaruh black border.
8. Menghasilkan binary segmentation mask.

#### Experiment 2 – K-Means Clustering

Segmentasi berdasarkan pengelompokan piksel menggunakan kemiripan karakteristik warna dalam ruang warna Lab.

Eksperimen dilakukan dengan dua variasi jumlah cluster:

- K-Means K = 3
- K-Means K = 4

Tahapan:

1. Mengonversi citra dari BGR ke Lab.
2. Mengambil piksel dari valid area.
3. Melakukan clustering berdasarkan karakteristik warna.
4. Menghasilkan visualisasi masing-masing cluster.
5. Mengidentifikasi cluster yang merepresentasikan area polip.
6. Membentuk binary segmentation mask.

#### Experiment 3 – Channel Cr Segmentation

Segmentasi menggunakan komponen Cr dari ruang warna YCrCb.

Pendekatan ini dieksplorasi untuk melihat kemampuan komponen warna Cr dalam memisahkan area polip dari jaringan di sekitarnya.

Tahapan:

1. Mengonversi citra dari BGR ke YCrCb.
2. Mengambil Channel Cr.
3. Melakukan Gaussian Blur dengan kernel 5×5.
4. Menerapkan Otsu Thresholding pada valid area.
5. Menghasilkan dua variasi hasil segmentasi.

**Option 1 – Otsu Cr**

Menggunakan hasil thresholding Channel Cr sebagai binary mask.

**Option 2 – Otsu Cr + Morphological Processing**

Menambahkan proses:

- Morphological Closing.
- Morphological Opening.
- Border Removal.

Kedua variasi dibandingkan untuk mengetahui pengaruh operasi morfologi terhadap hasil segmentasi.

### 4.5 Segmentation Evaluation

Setiap hasil segmentasi dibandingkan dengan Ground Truth Mask untuk mengukur tingkat kesesuaian area prediksi terhadap anotasi referensi.

Metrik evaluasi yang digunakan:

| Metric | Description |
|---|---|
| IoU (Intersection over Union) | Mengukur irisan area prediksi dan Ground Truth. |
| Dice Coefficient | Mengukur tingkat kemiripan dua binary mask. |
| Precision | Mengukur ketepatan piksel yang diprediksi sebagai polip. |
| Recall | Mengukur kemampuan mendeteksi piksel polip yang sebenarnya. |

Evaluasi dilakukan secara visual dan kuantitatif.

Hasil setiap pendekatan dibandingkan untuk menentukan metode dengan performa segmentasi terbaik pada sampel pengujian.

### 4.6 Mask Cleaning

Setelah hasil segmentasi diperoleh, dilakukan pembersihan mask sebelum ekstraksi fitur.

Metode yang digunakan adalah **Connected Component Labeling**.

Tahapan:

1. Membaca binary segmentation mask.
2. Melakukan labeling terhadap komponen piksel yang saling terhubung menggunakan `measure.label`.
3. Mengidentifikasi komponen berdasarkan luas area.
4. Mempertahankan komponen dengan area terbesar (*Largest Connected Component*).
5. Menghilangkan komponen lain yang dianggap sebagai noise.
6. Menghasilkan `clean_binary`.

Hasil mask bersih digunakan sebagai input untuk proses ekstraksi fitur.

### 4.7 Feature Extraction

Ekstraksi fitur dilakukan untuk memperoleh karakteristik geometris dari objek polip berdasarkan `clean_binary`.

Implementasi menggunakan `regionprops` dari Scikit-image dan perhitungan geometri tambahan.

Fitur yang dianalisis meliputi:

| Category | Feature | Description |
|---|---|---|
| Area | Area | Luas area objek berdasarkan jumlah piksel. |
| Boundary | Perimeter | Panjang batas objek. |
| Bounding Box | Width | Lebar kotak pembatas objek. |
| Bounding Box | Height | Tinggi kotak pembatas objek. |
| Bounding Box | Extent | Rasio area objek terhadap luas bounding box. |
| Convex Hull | Convex Hull Area | Luas selubung cembung objek. |
| Convex Hull | Solidity | Rasio luas objek terhadap luas convex hull. |
| Axis | Major Axis Length | Panjang sumbu utama objek. |
| Axis | Minor Axis Length | Panjang sumbu minor objek. |
| Position | Centroid X | Koordinat horizontal pusat objek. |
| Position | Centroid Y | Koordinat vertikal pusat objek. |
| Shape | Aspect Ratio Axis | Perbandingan panjang sumbu utama terhadap sumbu minor (`Major / Minor`). |
| Shape | Aspect Ratio Bounding Box | Perbandingan lebar terhadap tinggi kotak pembatas (`Width / Height`). |
| Geometry | Maximum Feret Diameter | Jarak maksimum antara dua titik pada batas objek. |

### 4.8 Feature Analysis

Hasil ekstraksi fitur dari seluruh sampel dikumpulkan dalam bentuk tabel numerik.

Analisis dilakukan melalui:

- Rekapitulasi hasil ekstraksi setiap citra.
- Statistik deskriptif seperti mean, median, minimum, maksimum, dan standar deviasi.
- Visualisasi perbandingan fitur antar-citra.
- Pengamatan variasi ukuran dan bentuk objek.
- Analisis karakteristik geometris berdasarkan fitur yang diperoleh.

Hasil analisis digunakan untuk menjelaskan karakteristik objek polip pada sampel yang diteliti.

## 5. Project Workflow

Alur utama penyelesaian proyek:

1. Dataset Acquisition.
2. Data Selection.
3. Image Preprocessing.
4. Black Border Detection and Valid Area Masking.
5. Image Color Space Conversion.
6. Segmentation Experiments:
   - Otsu Thresholding.
   - K-Means Clustering (K=3 and K=4).
   - Channel Cr Segmentation.
7. Segmentation Visualization.
8. Ground Truth Comparison.
9. Segmentation Evaluation (IoU, Dice, Precision, Recall).
10. Best Segmentation Method Selection.
11. Connected Component Labeling.
12. Largest Connected Component Selection.
13. Feature Extraction.
14. Feature Analysis and Visualization.
15. Final Result and Conclusion.

## 6. Tools and Technologies

| Tools | Usage |
|---|---|
| Python | Main programming language |
| Google Colab / Jupyter Notebook | Development environment |
| OpenCV | Image processing and color conversion |
| NumPy | Numerical computation |
| Pandas | Data management and tabulation |
| Matplotlib | Image and result visualization |
| Scikit-image | Image processing, labeling, and feature extraction |
| Scikit-learn | K-Means clustering |

## 7. Repository Structure

Struktur repository final (siap dikumpulkan dan digunakan sebagai bahan laporan):

```text
Project-akhir/
│
├── .gitignore
├── README.md
├── LAPORAN_AKHIR.md               # Laporan akhir gabungan lengkap (NB 01–04)
├── requirements.txt
├── 00_flowchart.mermaid
│
├── 01_Preprocessing_&_Segmentasi.ipynb
├── 02_Persiapan_Ekstraksi_Fitur.ipynb
├── 03_Ekstraksi_Fitur_Image.ipynb
├── 03_Ekstraksi_Fitur_Tabular.ipynb
├── 04_Hasil_Akhir_&_Kesimpulan.ipynb
│
├── Datasets/                      # 25 citra endoskopi & Ground Truth mask terpilih
│   ├── Images/
│   └── Masks/
│
├── Hasil_Percobaan/               # Visualisasi perbandingan 3 metode segmentasi (NB 01)
│   ├── Percobaan_1/               # Otsu Grayscale
│   ├── Percobaan_1_Final/         # Otsu Grayscale + Morfologi (terpilih)
│   ├── Percobaan_2/               # K-Means Lab (K=3 & K=4)
│   └── Percobaan_3/               # Otsu Channel Cr (YCrCb)
│
├── Hasil_Segmentasi/              # Artefak segmentasi final (NB 02)
│   ├── Mask_Biner/                # 25 binary mask (*_mask.png)
│   └── Objek_RGB/                 # 25 objek polip RGB (*_seg.png)
│
├── Visualisasi_Fitur/             # Visualisasi noise removal & fitur bentuk 2x3 (NB 03 Image)
│   ├── Tahapan_Noise_Removal/     # 25 gambar tahapan pembersihan mask
│   ├── *_gabungan.png             # 25 gambar gabungan 6 panel
│   └── ringkasan_fitur_bentuk.csv
│
└── Hasil_Ekstraksi/               # Tabel fitur, statistik, grafik, & pengelompokan IoU (NB 03 Tabular & NB 04)
    ├── features.csv
    ├── hasil_ekstraksi_fitur_25_citra.csv
    ├── statistik_deskriptif_25_citra.csv
    ├── perbandingan_prediksi_vs_gt.csv
    ├── ringkasan_perbandingan_prediksi_vs_gt.csv
    ├── peringkat_kemiripan_mask_vs_gt.csv
    ├── ringkasan_iou_per_kelompok.csv
    ├── hasil_dikelompokkan_per_kategori.csv
    ├── analisis_error_per_kelompok.csv
    ├── analisis_per_citra.txt
    ├── contoh_pembahasan_bab_iv.txt
    ├── daftar_output.json
    ├── grafik_5_fitur_utama.png
    ├── grafik_peringkat_kemiripan.png
    ├── grafik_iou_per_kelompok.png
    ├── overlay_top_5.png
    ├── overlay_bottom_5.png
    ├── Lampiran_Analisis/         # 25 teks narasi + 5 gambar contoh pembahasan Bab IV
    └── Kelompok_Kategori/         # CSV, overlay, & laporan teks terkelompok per kategori IoU
```

## 8. Key Results Summary

### 8.1 Metode Segmentasi Terpilih
- **Otsu Thresholding Grayscale + Operasi Morfologi (Percobaan 1)** menjadi metode terbaik dengan rata-rata *Pixel Accuracy* **84.16%** (96% citra mencapai akurasi > 0.70), mengungguli K-Means (Lab) dan Channel Cr (YCrCb).

### 8.2 Evaluasi Kemiripan (IoU) & Pengelompokan 5 Kategori (25 Citra)
Rata-rata IoU keseluruhan = **0.6070** (Median = **0.6348**, rentang `0.2420 – 0.8955`):

| Kategori | Batas IoU | Titik Tengah Batas | Jumlah Citra (%) | Mean IoU | Median IoU (Nilai Tengah) | Rentang Aktual |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 🔵 Sangat Baik | `IoU ≥ 0.85` | 0.925 | 1 (4.0%) | 0.8955 | 0.8955 | 0.8955 |
| 🟢 Baik | `0.75 ≤ IoU < 0.85` | 0.800 | 4 (16.0%) | 0.8184 | 0.8224 | 0.7949 – 0.8340 |
| 🟡 Cukup | `0.60 ≤ IoU < 0.75` | 0.675 | 9 (36.0%) | 0.6644 | 0.6639 | 0.6207 – 0.7216 |
| 🟠 Kurang | `0.40 ≤ IoU < 0.60` | 0.500 | 9 (36.0%) | 0.4986 | 0.4990 | 0.4118 – 0.5885 |
| 🔴 Buruk | `IoU < 0.40` | 0.200 | 2 (8.0%) | 0.2695 | 0.2695 | 0.2420 – 0.2970 |

## 9. How to Run

1. Instal dependensi:
   ```bash
   pip install -r requirements.txt
   ```
2. Jalankan notebook secara berurutan dari root direktori proyek:
   1. `01_Preprocessing_&_Segmentasi.ipynb` — perbandingan 3 metode segmentasi & evaluasi.
   2. `02_Persiapan_Ekstraksi_Fitur.ipynb` — menyimpan mask biner & objek RGB metode terpilih ke `Hasil_Segmentasi/`.
   3. `03_Ekstraksi_Fitur_Image.ipynb` — visualisasi noise removal & fitur bentuk 2×3 ke `Visualisasi_Fitur/`.
   4. `03_Ekstraksi_Fitur_Tabular.ipynb` — ekstraksi 14 fitur geometris ke `Hasil_Ekstraksi/features.csv`.
   5. `04_Hasil_Akhir_&_Kesimpulan.ipynb` — tabel final, statistik, grafik, pengelompokan 5 kategori IoU, analisis pola error, dan kesimpulan akhir.

## 10. Expected Outputs

Hasil yang diharapkan dari proyek ini meliputi:

1. Citra hasil preprocessing.
2. Visualisasi deteksi black border dan valid area.
3. Hasil segmentasi dari ketiga pendekatan eksperimen.
4. Binary segmentation mask.
5. Perbandingan hasil segmentasi dengan Ground Truth Mask.
6. Nilai evaluasi IoU, Dice, Precision, dan Recall.
7. Hasil pemilihan metode segmentasi terbaik.
8. Visualisasi hasil pembersihan mask.
9. Hasil ekstraksi fitur geometris.
10. Tabel hasil ekstraksi fitur seluruh sampel.
11. Statistik dan grafik analisis fitur.
12. Kesimpulan hasil pengolahan citra.

## 11. Limitations

Beberapa batasan dalam proyek ini:

- Analisis menggunakan 25 citra yang dipilih secara manual dari hasil eksplorasi awal.
- Segmentasi menggunakan pendekatan pengolahan citra digital konvensional, bukan Machine Learning atau Deep Learning.
- Hasil segmentasi dapat dipengaruhi oleh variasi warna, pencahayaan, tekstur, dan kondisi jaringan pada citra endoskopi.
- Pemilihan komponen terbesar mengasumsikan bahwa komponen utama merepresentasikan objek polip.
- Pengukuran fitur dilakukan dalam satuan piksel, bukan ukuran fisik seperti milimeter.
- Hasil ekstraksi fitur menggambarkan karakteristik geometris mask dan bukan merupakan diagnosis medis.

## 12. References

1. Jha, D., et al. (2020). Kvasir-SEG: A segmented polyp dataset. *MultiMedia Modeling*, 451–462. https://doi.org/10.1007/978-3-030-37734-2_37

2. Otsu, N. (1979). A threshold selection method from gray-level histograms. *IEEE Transactions on Systems, Man, and Cybernetics*, 9(1), 62–66. https://doi.org/10.1109/TSMC.1979.4310076

3. van der Walt, S., et al. (2014). scikit-image: Image processing in Python. *PeerJ*, 2, e453. https://doi.org/10.7717/peerj.453

4. Borgli, H., et al. (2020). HyperKvasir, a comprehensive multi-class image and video dataset for gastrointestinal endoscopy. *Scientific Data*, 7, 283. https://doi.org/10.1038/s41597-020-00622-y

---

**Project Category:** Biomedical Image Processing

**Approach:** Conventional Digital Image Processing

**Dataset:** Kvasir-SEG

**Main Tasks:** Image Segmentation, Segmentation Evaluation, and Geometrical Feature Extraction

**Year:** 2026