# Laporan Akhir Proyek Pengolahan Citra Biomedis
## Segmentasi Citra Polip Endoskopi dan Ekstraksi Fitur Geometris pada Dataset Kvasir-SEG Menggunakan Pendekatan Pengolahan Citra Digital Konvensional

**Dataset:** Kvasir-SEG (25 Citra Terpilih)  
**Pendekatan:** Pengolahan Citra Digital Konvensional (Non-Machine Learning / Non-Deep Learning)  
**Cakupan Pembahasan:** Gabungan Hasil Notebook `01` hingga `04`  

---

## Ringkasan Eksekutif

Proyek ini mengimplementasikan rangkaian pengolahan citra digital konvensional untuk melakukan **segmentasi area polip kolorektal** dan **ekstraksi 14 fitur geometris** pada 25 citra endoskopi terpilih dari dataset **Kvasir-SEG**. Tiga metode segmentasi dibandingkan terhadap *Ground Truth Mask*, yaitu **Otsu Thresholding Grayscale + Morfologi**, **K-Means Clustering ruang Lab (K=3 dan K=4)**, dan **Otsu Thresholding pada Channel Cr (YCrCb)**.

Hasil utama dari seluruh tahapan eksperimen (Notebook `01`–`04`) adalah:

1. **Metode Segmentasi Terbaik:** **Otsu Thresholding Grayscale + Operasi Morfologi (Percobaan 1)** menghasilkan kinerja tertinggi di antara ketiga pendekatan, dengan rata-rata *Pixel Accuracy* **84,16%** (`96%` citra melebihi ambang 0,70), *IoU* awal **0,5517**, dan *Dice Coefficient* **0,6958**.
2. **Dampak Pembersihan Mask (*Largest Connected Component*):** Penghapusan **645 komponen noise** dari total 670 komponen mentah (rata-rata 26,8 komponen/citra) berhasil **meningkatkan rata-rata IoU dari `0,5517` menjadi `0,6070`** (+0,0553 atau **+10,0% relatif**) dengan nilai tengah (**Median IoU**) sebesar **`0,6348`**.
3. **Pengelompokan 5 Kategori IoU (25 Citra):** Sebanyak **14 citra (56,0%)** berada pada kategori **Cukup hingga Sangat Baik (`IoU ≥ 0,60`)**—terdiri atas **1 Sangat Baik** (`IoU = 0,8955`), **4 Baik** (`Mean = 0,8184`, `Median = 0,8224`), dan **9 Cukup** (`Mean = 0,6644`, `Median = 0,6639`)—sementara **11 citra (44,0%)** masuk kategori **Kurang** (`9 citra`, `Mean = 0,4986`, `Median = 0,4990`) dan **Buruk** (`2 citra`, `Mean = 0,2695`, `Median = 0,2695`), yang terutama disebabkan oleh *over-segmentation* (6 citra) dan *under-segmentation* (2 citra).
4. **Karakteristik Geometris 25 Polip:** Luas polip rata-rata **`84.406,0 px²`** (Median `73.040,0 px²`, CV `59,4%`), kekompakan (*Solidity*) rata-rata **`0,857`** (cukup kompak), proporsi (*Aspect Ratio Bounding Box*) rata-rata **`1,000`** (relatif seimbang), dan *Maximum Feret Diameter* rata-rata **`432,8 px`**.

---

## BAB I — Pendahuluan

### 1.1 Latar Belakang
Citra endoskopi saluran pencernaan memiliki tantangan visual yang kompleks, antara lain variasi pencahayaan, refleksi spekular, keberadaan tepi hitam (*black border*), serta kesamaan warna antara jaringan polip dan mukosa di sekitarnya. Pemisahan objek polip (*segmentasi*) dan pengukuran karakteristik bentuknya (*ekstraksi fitur geometris*) merupakan langkah mendasar dalam analisis citra biomedis untuk mendeskripsikan ukuran, proporsi, kekompakan, dan dimensi objek secara kuantitatif.

Proyek ini berfokus pada pendekatan **pengolahan citra digital konvensional** (tanpa Machine Learning maupun Deep Learning), sehingga setiap tahapan pemrosesan—mulai dari *preprocessing*, *thresholding*, *clustering*, operasi morfologi, hingga ekstraksi properti bentuk—bersifat transparan, terukur, dan dapat dianalisis secara langsung terhadap *Ground Truth*.

### 1.2 Tujuan Proyek
1. Menerapkan *preprocessing*, deteksi *black border*, dan pembentukan *valid area mask* pada citra endoskopi.
2. Mengimplementasikan dan membandingkan tiga pendekatan segmentasi konvensional (Otsu Grayscale, K-Means Lab, dan Otsu Channel Cr).
3. Mengevaluasi hasil segmentasi terhadap *Ground Truth Mask* menggunakan *Pixel Accuracy*, *IoU*, *Dice Coefficient*, *Precision*, dan *Recall*, lalu menentukan metode terbaik.
4. Membersihkan mask hasil segmentasi menggunakan *Connected Component Labeling* (*Largest Connected Component*).
5. Mengekstraksi dan menganalisis **14 fitur geometris** pada 25 citra polip serta membandingkannya terhadap *Ground Truth*.
6. Mengelompokkan hasil segmentasi ke dalam **5 kategori IoU** (*Sangat Baik, Baik, Cukup, Kurang, Buruk*), menghitung **IoU & nilai tengah per kelompok**, serta mengidentifikasi pola kesalahan segmentasi (*over- vs under-segmentation*).

### 1.3 Dataset & Seleksi Sampel
Dataset yang digunakan adalah **Kvasir-SEG** (*A Segmented Polyp Dataset for Computer Aided Gastrointestinal Disease Detection*, Simula Research Laboratory), yang menyediakan pasangan citra endoskopi RGB dan *Ground Truth* mask biner.

| Tahap Seleksi | Jumlah Citra | Keterangan |
| :--- | :---: | :--- |
| Eksplorasi awal dataset Kvasir-SEG | 1.000 | Pengujian awal seluruh citra |
| Penyaringan kualitas segmentasi | 200 | Citra dengan hasil segmentasi awal yang dinilai memadai |
| **Sampel final analisis lanjutan** | **25** | Dipilih untuk evaluasi komparatif, ekstraksi 14 fitur, dan pelaporan |

> **Catatan:** Seluruh angka statistik dan kesimpulan pada laporan ini merepresentasikan **25 citra sampel terpilih**, bukan populasi keseluruhan dataset Kvasir-SEG, dan tidak dimaksudkan sebagai alat diagnosis medis.

---

## BAB II — Metodologi & Pipeline Pengolahan Citra

Alur kerja proyek terbagi menjadi 4 tahap utama yang diimplementasikan secara berurutan pada 5 notebook (`01` hingga `04`), sebagaimana divisualisasikan pada [`00_flowchart.mermaid`](00_flowchart.mermaid):

| Tahap | Notebook | Input | Output Utama |
| :---: | :--- | :--- | :--- |
| **1** | `01_Preprocessing_&_Segmentasi.ipynb` | `Datasets/Images`, `Datasets/Masks` | `Hasil_Percobaan/` (Percobaan 1, 1 Final, 2, 3) & tabel komparasi |
| **2** | `02_Persiapan_Ekstraksi_Fitur.ipynb` | `Datasets/Images`, `Datasets/Masks` | `Hasil_Segmentasi/Mask_Biner/` & `Objek_RGB/` (25 citra final) |
| **3A** | `03_Ekstraksi_Fitur_Image.ipynb` | `Hasil_Segmentasi/`, `Datasets/Masks` | `Visualisasi_Fitur/` (noise removal, overlay 2×3, `ringkasan_fitur_bentuk.csv`) |
| **3B** | `03_Ekstraksi_Fitur_Tabular.ipynb` | `Hasil_Segmentasi/`, `Datasets/` | `Hasil_Ekstraksi/features.csv` (fitur mask & GT untuk 25 citra) |
| **4** | `04_Hasil_Akhir_&_Kesimpulan.ipynb` | `Hasil_Ekstraksi/features.csv`, `Hasil_Segmentasi/`, `Datasets/` | Tabel 25 citra, statistik, grafik, pengelompokan 5 kategori IoU, analisis error, & lampiran |

### 2.1 Preprocessing & Valid Area Masking
Setiap citra endoskopi dikonversi ke ruang warna yang sesuai (`Grayscale`, `CIELAB`, atau `YCrCb`). Area bingkai hitam (*black border*) dideteksi menggunakan *connected components* pada piksel gelap (`intensitas ≤ 15`) yang menyentuh tepi citra, sehingga dihasilkan `valid_mask` agar piksel luar bingkai tidak memengaruhi perhitungan ambang Otsu maupun klasterisasi K-Means.

### 2.2 Metrik Evaluasi & Batas Kategori IoU
Evaluasi kemiripan mask prediksi ($P$) terhadap *Ground Truth* ($G$) menggunakan empat metrik standar:

- **IoU (Intersection over Union):** $\text{IoU} = \frac{|P \cap G|}{|P \cup G|}$
- **Dice Coefficient:** $\text{Dice} = \frac{2|P \cap G|}{|P| + |G|}$
- **Precision:** $\text{Precision} = \frac{|P \cap G|}{|P|}$ (kebersihan prediksi dari *False Positive*)
- **Recall:** $\text{Recall} = \frac{|P \cap G|}{|G|}$ (kelengkapan deteksi terhadap *Ground Truth*)

Untuk mengelompokkan kualitas segmentasi secara terstruktur, ditetapkan **5 kategori batas IoU** beserta **titik tengah batas (midpoint interval)**:

| Kelompok Kategori | Batas IoU | Rentang Interval | Titik Tengah Batas | Warna Grafik |
| :--- | :--- | :---: | :---: | :--- |
| 🔵 **Sangat Baik** | `IoU ≥ 0,85` | 0,85 – 1,00 | 0,925 | Biru (`#2563EB`) |
| 🟢 **Baik** | `0,75 ≤ IoU < 0,85` | 0,75 – 0,85 | 0,800 | Hijau (`#16A34A`) |
| 🟡 **Cukup** | `0,60 ≤ IoU < 0,75` | 0,60 – 0,75 | 0,675 | Kuning (`#FACC15`) |
| 🟠 **Kurang** | `0,40 ≤ IoU < 0,60` | 0,40 – 0,60 | 0,500 | Oranye (`#F97316`) |
| 🔴 **Buruk** | `IoU < 0,40` | 0,00 – 0,40 | 0,200 | Merah Gelap (`#B91C1C`) |

---

## BAB III — Hasil & Pembahasan Tahap 1 & 2: Segmentasi Citra
*(Berdasarkan `01_Preprocessing_&_Segmentasi.ipynb` dan `02_Persiapan_Ekstraksi_Fitur.ipynb`)*

### 3.1 Perbandingan Tiga Pendekatan Segmentasi (25 Citra)
Tiga pendekatan segmentasi diujikan pada 25 citra yang sama. Rangkuman hasil evaluasi kuantitatif seluruh percobaan disajikan pada tabel berikut:

| Pendekatan & Variasi | Proporsi Citra Acc > 0,70 | Rata-rata Pixel Accuracy | Mean IoU | Mean Dice | Mean Precision | Mean Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Percobaan 1 — Otsu (Grayscale)** | **96,0%** (24/25) | 0,8366 | — | — | — | — |
| **Percobaan 1 — Otsu + Morfologi (Grayscale)** ⭐ | **96,0%** (24/25) | **0,8416** | **0,5517** | **0,6958** | **0,6579** | **0,8109** |
| Percobaan 2 — K-Means Lab (`K=3`, C1 / C2) | 36,0% / 36,0% | 0,6101 / 0,6432 | 0,2271 | 0,3128 | 0,3314 | 0,3332 |
| Percobaan 2 — K-Means Lab (`K=4`, C1 / C2) | 40,0% / 52,0% | 0,6503 / 0,7165 | 0,1869 | 0,2706 | 0,3490 | 0,2499 |
| Percobaan 3 — Otsu Channel Cr (YCrCb) | 68,0% (17/25) | 0,7205 | 0,4193 | 0,5626 | 0,5020 | 0,7572 |
| Percobaan 3 — Otsu Channel Cr + Morfologi | 68,0% (17/25) | 0,7200 | 0,4206 | 0,5636 | 0,5017 | 0,7612 |

### 3.2 Pembahasan Pemilihan Metode Terbaik
1. **Keunggulan Percobaan 1 (Otsu Grayscale + Morfologi):**
   - Menempati peringkat tertinggi pada seluruh metrik evaluasi (*Pixel Accuracy* **0,8416**, *IoU* **0,5517**, *Dice* **0,6958**, *Precision* **0,6579**, dan *Recall* **0,8109**).
   - Penambahan operasi morfologi (*opening* dan *closing* kernel $5 \times 5$) memperbaiki rata-rata *Pixel Accuracy* dari `0,8366` menjadi `0,8416` dengan mengurangi bintik kecil dan menutup lubang di dalam objek.
   - Sebanyak **24 dari 25 citra (96%)** mencapai *Pixel Accuracy* di atas 0,70 (tertinggi `cju1fr4etsmrr09933u4t4aql` sebesar `0,9634`, terendah `cju2qqn5ys4uo0988ewrt2ip2` sebesar `0,6095`).
2. **Kelemahan Percobaan 2 (K-Means Lab):**
   - Menghasilkan *IoU* paling rendah (`0,2271` untuk $K=3$ dan `0,1869` untuk $K=4$) karena label klaster *foreground* (polip) berpindah-pindah antar citra akibat variasi warna mukosa, serta perhitungan metrik dilakukan merata ke seluruh klaster tanpa seleksi klaster otomatis.
3. **Posisi Percobaan 3 (Channel Cr YCrCb):**
   - Berada di posisi menengah (*IoU* `0,4206`, *Dice* `0,5636`, *Pixel Accuracy* `0,7200`). Meskipun kanal krominansi merah (`Cr`) membantu pada beberapa polip kemerahan, kemiripan rona merah antara polip dan dinding kolon di sekitarnya menyebabkan kebocoran area (*Precision* hanya `0,5017`).

### 3.3 Persiapan Artefak Segmentasi Final (Notebook 02)
Berdasarkan hasil di atas, `02_Persiapan_Ekstraksi_Fitur.ipynb` mengeksekusi ulang **Percobaan 1 (Otsu Grayscale + Morfologi)** pada 25 citra dan menyimpan seluruh keluaran final secara terpisah ke:
- `Hasil_Segmentasi/Mask_Biner/` — 25 mask biner (`*_mask.png`)
- `Hasil_Segmentasi/Objek_RGB/` — 25 citra objek polip tersegmentasi (`*_seg.png`)

---

## BAB IV — Hasil & Pembahasan Tahap 3: Pembersihan Mask & Ekstraksi 14 Fitur Geometris
*(Berdasarkan `03_Ekstraksi_Fitur_Image.ipynb`, `03_Ekstraksi_Fitur_Tabular.ipynb`, dan `04_Hasil_Akhir_&_Kesimpulan.ipynb` Bagian 2–7)*

### 4.1 Efektivitas Pembersihan Mask (*Largest Connected Component*)
Mask mentah hasil Otsu + Morfologi masih mengandung serpihan piksel *noise* terpisah di sekitar objek utama. Dengan menerapkan *Connected Component Labeling* (`skimage.measure.label`) dan mempertahankan **komponen terhubung dengan luas terbesar**, diperoleh hasil:

- **Total komponen mentah pada 25 citra:** `670` komponen (rata-rata **`26,8` komponen/citra**, minimum `2`, maksimum `88`).
- **Total komponen noise yang dibuang:** **`645` komponen** (`96,3%` dari seluruh komponen mentah), menyisakan tepat `1` objek utama per citra.
- **Dampak terhadap akurasi segmentasi:** Rata-rata **IoU meningkat dari `0,5517`** (sebelum pembersihan noise di NB 01/02) **menjadi `0,6070`** (setelah pembersihan noise di NB 04), atau kenaikan sebesar **`+0,0553` (+10,0% relatif)**. Hal ini membuktikan bahwa tahap *mask cleaning* tidak hanya penting bagi kestabilan ekstraksi fitur, tetapi juga secara nyata memperbaiki akurasi area segmentasi.

Visualisasi tahapan *noise removal* dan panel fitur `2×3` (Prediksi, GT, Overlay, Bounding Box, Convex Hull, Major/Minor Axis) untuk seluruh 25 citra tersimpan di folder `Visualisasi_Fitur/`.

### 4.2 Statistik Deskriptif 14 Fitur Geometris (25 Citra)
Dari `clean_binary`, diekstraksi **14 fitur geometris** yang mencakup luas, batas, kotak pembatas, selubung cembung, sumbu elips, posisi pusat, proporsi bentuk, dan diameter Feret maksimum:

| No. | Fitur Geometris | Mean | Median | Min | Max | Std (6 Fitur Utama) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | **Area** (px²) | 84.406,00 | 73.040,00 | 23.994,00 | 276.956,00 | 50.164,69 |
| 2 | **Perimeter** (px) | 2.077,59 | 1.996,93 | 834,50 | 3.689,08 | 801,73 |
| 3 | **Width** (px) | 355,32 | 340,00 | 195,00 | 707,00 | — |
| 4 | **Height** (px) | 365,64 | 384,00 | 182,00 | 576,00 | — |
| 5 | **Solidity** | 0,857 | 0,871 | 0,720 | 0,971 | 0,064 |
| 6 | **Extent** | 0,624 | 0,628 | 0,484 | 0,730 | 0,066 |
| 7 | **Convex Hull Area** (px²) | 99.042,64 | 84.792,00 | 27.533,00 | 301.865,00 | — |
| 8 | **Major Axis Length** (px) | 409,65 | 396,13 | 195,95 | 689,42 | — |
| 9 | **Minor Axis Length** (px) | 273,00 | 269,50 | 161,81 | 525,17 | — |
| 10 | **Centroid X** (px) | 315,88 | 325,81 | 102,49 | 697,83 | — |
| 11 | **Centroid Y** (px) | 331,45 | 329,93 | 177,44 | 647,55 | — |
| 12 | **Aspect Ratio Axis** | 1,555 | 1,510 | 1,111 | 2,681 | — |
| 13 | **Aspect Ratio Bounding Box** | 1,000 | 0,920 | 0,551 | 1,727 | 0,289 |
| 14 | **Maximum Feret Diameter** (px) | 432,76 | 424,47 | 224,29 | 727,08 | 99,35 |

![Grafik 5 Fitur Utama 25 Citra Polip](Hasil_Ekstraksi/grafik_5_fitur_utama.png)

### 4.3 Analisis 5 Pertanyaan Karakteristik Objek Polip
1. **Ukuran rata-rata objek:** Luas rata-rata polip adalah `84.406,0 px²` (`SD = 50.164,7 px²`).
2. **Variasi ukuran:** Koefisien variasi (*CV*) luas mencapai **`59,4%` (tinggi)** dengan rentang sangat lebar (`23.994 – 276.956 px²`), dipengaruhi oleh perbedaan ukuran fisik polip dan jarak kamera endoskopi.
3. **Kekompakan objek (*Solidity*):** Rata-rata `0,857` (minimum `0,720`, maksimum `0,971`) menunjukkan objek **cukup kompak**, dengan sebagian besar luas objek mengisi selubung cembungnya (*convex hull*).
4. **Kecenderungan bentuk (*Aspect Ratio*):** Rata-rata *Aspect Ratio Bounding Box* tepat **`1,000`** (seimbang/mendekati persegi secara orientasi sumbu citra), sementara *Aspect Ratio Axis* rata-rata `1,555` menunjukkan bentuk alami polip cenderung sedikit lonjong (oval) mengikuti sumbu utamanya.
5. **Dimensi maksimum (*Feret Diameter*):** Rata-rata `432,8 px` (`SD = 99,3 px`, rentang `224,3 – 727,1 px`).

### 4.4 Perbandingan Fitur Predicted Mask vs Ground Truth
| Fitur | Pred (Mean) | GT (Mean) | Selisih Absolut (Mean) | Selisih Relatif (%) |
| :--- | :---: | :---: | :---: | :---: |
| Area (px²) | 84.406,00 | 84.803,92 | 28.723,84 | 50,60% |
| Perimeter (px) | 2.077,59 | 1.174,50 | 923,17 | **84,64%** |
| Width (px) | 355,32 | 339,00 | 60,72 | 23,50% |
| Height (px) | 365,64 | 333,68 | 78,28 | 27,63% |
| Solidity | 0,857 | 0,899 | 0,114 | **14,16%** |
| Aspect Ratio Bounding Box | 1,000 | 1,061 | 0,169 | 16,28% |
| Maximum Feret Diameter (px) | 432,76 | 420,10 | 104,14 | 30,41% |

**Temuan analitis penting:**
- **Selisih relatif terendah** terjadi pada fitur bentuk global seperti **Solidity (`14,16%`)** dan **Aspect Ratio (`16,28%`)**, menunjukkan bahwa struktur proporsi dan kekompakan mask prediksi cukup mendekati *Ground Truth*.
- **Selisih relatif tertinggi** terjadi pada **Perimeter (`84,64%`)** karena tepi mask hasil *Otsu thresholding* cenderung bergerigi (*jagged boundary*) dan memiliki lekukan halus di pinggir objek, sedangkan anotasi manual *Ground Truth* berupa poligon halus.
- Meskipun **rata-rata Area** prediksi (`84.406 px²`) dan GT (`84.804 px²`) tampak hampir sama, **selisih relatif per citra mencapai `50,60%`**. Hal ini terjadi karena kesalahan saling meniadakan pada nilai rata-rata global—sebagian citra mengalami *over-segmentation* (luas jauh lebih besar dari GT) dan sebagian lainnya *under-segmentation* (luas lebih kecil dari GT).

### 4.5 Pembahasan 5 Citra Perwakilan (Untuk Bab IV)
| Perwakilan | Nama Citra | Area (px²) | Perimeter (px) | Solidity | AR BBox | Feret (px) | IoU (Kategori) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Area Terbesar** | `cju2uwz9f5yf1085506cfamfx` | 276.956 | 3.658,4 | 0,917 | 1,227 | 727,1 | 0,7949 (🟢 Baik) |
| **Area Terkecil** | `cju2ntxtdzlvu0799xl3j9pan` | 23.994 | 834,5 | 0,871 | 1,071 | 224,3 | 0,2970 (🔴 Buruk) |
| **Solidity Tertinggi** | `cju1fr4etsmrr09933u4t4aql` | 74.680 | 1.114,9 | **0,971** | 0,896 | 381,0 | **0,8955 (🔵 Sangat Baik)** |
| **Solidity Terendah** | `cju1c0qb4tzi308355wtsnp0y` | 162.335 | 2.880,5 | **0,720** | 1,150 | 588,1 | 0,6528 (🟡 Cukup) |
| **Median Area** | `cju1c6yfz42md08550zgoz3pw` | 86.278 | 1.790,4 | 0,875 | 0,685 | 451,4 | 0,5333 (🟠 Kurang) |

Citra dengan **Solidity tertinggi (`cju1fr4etsmrr09933u4t4aql`, Solidity `0,971`)** sekaligus menjadi citra dengan **IoU tertinggi (`0,8955`, peringkat #1)**, menandakan bahwa polip dengan bentuk kompak dan batas tegas paling mudah disegmentasi oleh metode Otsu. Sebaliknya, **Area terkecil (`cju2ntxtdzlvu0799xl3j9pan`)** memiliki IoU rendah (`0,2970`) karena polip kecil jauh lebih sensitif terhadap kebocoran area sekitar (*over-segmentation*).

---

## BAB V — Hasil & Pembahasan Tahap 4: Evaluasi IoU, Pengelompokan 5 Kategori, & Analisis Pola Error
*(Berdasarkan `04_Hasil_Akhir_&_Kesimpulan.ipynb` Bagian 9A–9H)*

### 5.1 Statistik IoU & Nilai Tengah per Kelompok Kategori
Secara keseluruhan pada 25 citra (setelah pembersihan *Largest Connected Component*):
- **Mean IoU Keseluruhan:** `0,6070` | **Median (Nilai Tengah) IoU:** `0,6348`
- **Rentang IoU:** `0,2420` (`cju0sxqiclckk08551ycbwhno`) hingga `0,8955` (`cju1fr4etsmrr09933u4t4aql`)

Rekapitulasi nilai **IoU per kelompok**, termasuk **Mean IoU**, **Median IoU (Nilai Tengah aktual)**, dan **Titik Tengah Batas** disajikan pada tabel berikut:

| Kategori | Batas IoU | Titik Tengah Batas | Jumlah (%) | Mean IoU | Median IoU (Nilai Tengah) | Rentang Aktual IoU | Std IoU | Mean Dice | Mean Precision | Mean Recall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 🔵 **Sangat Baik** | `IoU ≥ 0,85` | 0,925 | **1 (4,0%)** | **0,8955** | **0,8955** | 0,8955 (tunggal) | 0,0000 | 0,9449 | 0,9979 | 0,8972 |
| 🟢 **Baik** | `0,75 ≤ IoU < 0,85` | 0,800 | **4 (16,0%)** | **0,8184** | **0,8224** | 0,7949 – 0,8340 | 0,0185 | 0,9000 | 0,9339 | 0,8706 |
| 🟡 **Cukup** | `0,60 ≤ IoU < 0,75` | 0,675 | **9 (36,0%)** | **0,6644** | **0,6639** | 0,6207 – 0,7216 | 0,0297 | 0,7981 | 0,8585 | 0,7835 |
| 🟠 **Kurang** | `0,40 ≤ IoU < 0,60` | 0,500 | **9 (36,0%)** | **0,4986** | **0,4990** | 0,4118 – 0,5885 | 0,0584 | 0,6636 | 0,6719 | 0,7602 |
| 🔴 **Buruk** | `IoU < 0,40` | 0,200 | **2 (8,0%)** | **0,2695** | **0,2695** | 0,2420 – 0,2970 | 0,0389 | 0,4238 | 0,2807 | 0,8931 |

**Interpretasi Nilai Tengah per Kelompok:**
- Pada kelompok **🔵 Sangat Baik**, terdapat 1 citra dengan `IoU = 0,8955` (sehingga Mean dan Median bernilai sama `0,8955`, sedikit di bawah titik tengah interval batas `0,925`).
- Pada kelompok **🟢 Baik**, Mean (`0,8184`) dan Median (`0,8224`) berada **di atas** titik tengah batas (`0,800`), menandakan keempat citra di kelompok ini cenderung mendekati batas atas kategori Baik.
- Pada kelompok **🟡 Cukup** (`Mean = 0,6644`, `Median = 0,6639`) dan **🟠 Kurang** (`Mean = 0,4986`, `Median = 0,4990`), distribusi data sangat simetris dan tepat berada di sekitar titik tengah batas intervalnya (`0,675` dan `0,500`).
- Pada kelompok **🔴 Buruk**, kedua citra memiliki `IoU` `0,2420` dan `0,2970` (`Mean = Median = 0,2695`, di atas titik tengah batas `0,200`).

![Peringkat Kemiripan Mask vs GT dan Distribusi IoU](Hasil_Ekstraksi/grafik_peringkat_kemiripan.png)

![Perbandingan Mean, Median, Titik Tengah Batas, dan Sebaran IoU per Kelompok](Hasil_Ekstraksi/grafik_iou_per_kelompok.png)

### 5.2 Pengelompokan Lengkap Hasil 25 Citra per Kategori

#### 1) Kelompok 🔵 Sangat Baik (`IoU ≥ 0,85` — 1 Citra | Mean = 0,8955 | Median = 0,8955)
| No. | Peringkat | Nama Citra | IoU | Dice | Precision | Recall | Area (px²) | Solidity | Pola Error |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | #01 | `cju1fr4etsmrr09933u4t4aql` | 0,8955 | 0,9449 | 0,9979 | 0,8972 | 74.680 | 0,971 | Akurat / Seimbang |

![Overlay Kelompok Sangat Baik](Hasil_Ekstraksi/Kelompok_Kategori/overlay_kelompok_01_Sangat_Baik.png)

#### 2) Kelompok 🟢 Baik (`0,75 ≤ IoU < 0,85` — 4 Citra | Mean = 0,8184 | Median = 0,8224)
| No. | Peringkat | Nama Citra | IoU | Dice | Precision | Recall | Area (px²) | Solidity | Pola Error |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | #02 | `cju1cj3f0qi5n0993ut8f49rj` | 0,8340 | 0,9095 | 0,9318 | 0,8882 | 73.040 | 0,850 | Akurat / Seimbang |
| 2 | #03 | `cju2r6mt2om21099352pny5gw` | 0,8325 | 0,9086 | 0,9603 | 0,8622 | 87.890 | 0,776 | Akurat / Seimbang |
| 3 | #04 | `cju2rkjfwoxys0993x768l1j2` | 0,8123 | 0,8964 | 0,8829 | 0,9103 | 68.472 | 0,904 | Akurat / Seimbang |
| 4 | #05 | `cju2uwz9f5yf1085506cfamfx` | 0,7949 | 0,8857 | 0,9607 | 0,8216 | 276.956 | 0,917 | Akurat / Seimbang |

![Overlay Kelompok Baik](Hasil_Ekstraksi/Kelompok_Kategori/overlay_kelompok_02_Baik.png)

#### 3) Kelompok 🟡 Cukup (`0,60 ≤ IoU < 0,75` — 9 Citra | Mean = 0,6644 | Median = 0,6639)
| No. | Peringkat | Nama Citra | IoU | Dice | Precision | Recall | Area (px²) | Solidity | Pola Error |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | #06 | `cju2uokeg5jm20799xwgsyz89` | 0,7216 | 0,8383 | 1,0000 | 0,7216 | 67.965 | 0,802 | Cukup (Cenderung Under) |
| 2 | #07 | `cju2u4pymvc720988wsxrmi84` | 0,6874 | 0,8148 | 0,8793 | 0,7591 | 77.147 | 0,948 | Cukup (Seimbang) |
| 3 | #08 | `cju2wzu8wxtgu09880ku9x1pg` | 0,6755 | 0,8063 | 1,0000 | 0,6755 | 35.377 | 0,926 | Cukup (Cenderung Under) |
| 4 | #09 | `cju2xjz2ju8pe0993ysv9wg17` | 0,6713 | 0,8033 | 0,8418 | 0,7682 | 44.457 | 0,875 | Cukup (Seimbang) |
| 5 | #10 | `cju2sggy13na70855tbeoqgha` | 0,6639 | 0,7980 | 0,9916 | 0,6676 | 50.457 | 0,895 | Cukup (Cenderung Under) |
| 6 | #11 | `cju1c0qb4tzi308355wtsnp0y` | 0,6528 | 0,7899 | 0,6749 | 0,9522 | 162.335 | 0,720 | Cukup (Cenderung Over) |
| 7 | #12 | `cju1f15k3w4ct0835cmde6ypo` | 0,6520 | 0,7894 | 0,6958 | 0,9120 | 53.672 | 0,804 | Cukup (Cenderung Over) |
| 8 | #13 | `cju2nbdpmlmcj0993s1cht0dz` | 0,6348 | 0,7766 | 0,6462 | 0,9730 | 118.360 | 0,823 | Cukup (Cenderung Over) |
| 9 | #14 | `cju2xf8e5y2wm08359vcgk09b` | 0,6207 | 0,7660 | 0,9970 | 0,6219 | 66.396 | 0,802 | Cukup (Cenderung Under) |

![Overlay Kelompok Cukup](Hasil_Ekstraksi/Kelompok_Kategori/overlay_kelompok_03_Cukup.png)

#### 4) Kelompok 🟠 Kurang (`0,40 ≤ IoU < 0,60` — 9 Citra | Mean = 0,4986 | Median = 0,4990)
| No. | Peringkat | Nama Citra | IoU | Dice | Precision | Recall | Area (px²) | Rasio Pred/GT | Pola Error |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | #15 | `cju2okvco06xc0799kxe5n1qh` | 0,5885 | 0,7410 | 0,7529 | 0,7294 | 98.264 | 0,969 | Deviasi Campuran / Pergeseran |
| 2 | #16 | `cju2t9tdwuk700835kv0ljmtl` | 0,5700 | 0,7261 | 0,7090 | 0,7440 | 48.929 | 1,049 | Deviasi Campuran / Pergeseran |
| 3 | #17 | `cju1c6yfz42md08550zgoz3pw` | 0,5333 | 0,6956 | 0,6543 | 0,7424 | 86.278 | 1,135 | Deviasi Campuran / Pergeseran |
| 4 | #18 | `cju2top2ruxxy0988p1svx36g` | 0,5056 | 0,6716 | 0,5197 | 0,9489 | 111.920 | 1,826 | Over-segmentation |
| 5 | #19 | `cju2p0eveqtdc0835gpi3p93i` | 0,4990 | 0,6658 | 0,5138 | 0,9454 | 66.731 | 1,840 | Over-segmentation |
| 6 | #20 | `cju2wtwj87kys0855kx6mddzw` | 0,4788 | 0,6476 | 0,9978 | 0,4793 | 67.677 | 0,480 | Under-segmentation |
| 7 | #21 | `cju2qqn5ys4uo0988ewrt2ip2` | 0,4611 | 0,6311 | 0,9999 | 0,4611 | 80.961 | 0,461 | Under-segmentation |
| 8 | #22 | `cju2r2obh2bjm08553kng0rh7` | 0,4391 | 0,6103 | 0,4418 | 0,9865 | 98.229 | 2,233 | Over-segmentation |
| 9 | #23 | `cju2lberzkdzm09938cl40pog` | 0,4118 | 0,5834 | 0,4575 | 0,8049 | 118.177 | 1,759 | Over-segmentation |

![Overlay Kelompok Kurang](Hasil_Ekstraksi/Kelompok_Kategori/overlay_kelompok_04_Kurang.png)

#### 5) Kelompok 🔴 Buruk (`IoU < 0,40` — 2 Citra | Mean = 0,2695 | Median = 0,2695)
| No. | Peringkat | Nama Citra | IoU | Dice | Precision | Recall | Area (px²) | Rasio Pred/GT | Pola Error |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | #24 | `cju2ntxtdzlvu0799xl3j9pan` | 0,2970 | 0,4580 | 0,3170 | 0,8253 | 23.994 | 2,604 | Over-segmentation |
| 2 | #25 | `cju0sxqiclckk08551ycbwhno` | 0,2420 | 0,3896 | 0,2444 | 0,9610 | 51.786 | 3,933 | Over-segmentation |

![Overlay Kelompok Buruk](Hasil_Ekstraksi/Kelompok_Kategori/overlay_kelompok_05_Buruk.png)

### 5.3 Analisis Pola Error (Over- vs Under-Segmentation)
Distribusi pola error pada seluruh 25 citra (`analisis_error_per_kelompok.csv`):

| Pola Error | Jumlah Citra | Persentase | Karakteristik Utama |
| :--- | :---: | :---: | :--- |
| **Over-segmentation (Prediksi Melebar)** | 6 | 24,0% | `IoU < 0,60`, Recall tinggi (`0,80–0,99`), Precision rendah (`0,24–0,52`), luas prediksi `1,76× – 3,93×` GT |
| **Akurat / Seimbang** | 5 | 20,0% | `IoU ≥ 0,75` (kelompok Sangat Baik & Baik), Precision dan Recall sama-sama tinggi (`0,82–1,00`) |
| **Cukup (Cenderung Under-segmentation)** | 4 | 16,0% | `0,60 ≤ IoU < 0,75`, Precision sangat tinggi (`0,99–1,00`) namun sebagian tepi polip terpotong |
| **Deviasi Campuran / Pergeseran** | 3 | 12,0% | `0,53 ≤ IoU < 0,60`, rasio luas mendekati `1,0` tetapi posisi kontur bergeser |
| **Cukup (Cenderung Over-segmentation)** | 3 | 12,0% | `0,60 ≤ IoU < 0,75`, Recall tinggi (`0,91–0,97`) dengan sedikit pelebaran area |
| **Under-segmentation (Objek Terpotong)** | 2 | 8,0% | `IoU < 0,60`, Precision ~`1,00` namun Recall hanya `0,46–0,48` (lebih dari setengah polip terlewat) |
| **Cukup (Seimbang)** | 2 | 8,0% | `0,67 ≤ IoU < 0,69`, keseimbangan Precision & Recall moderat |

**Insight utama penyebab error:**
- **Penyebab dominan kegagalan pada kelompok Kurang & Buruk adalah *over-segmentation* (6 dari 11 citra)**, terutama pada citra berpolip kecil atau memiliki bayangan mukosa gelap di sekitar polip (`cju0sxqiclckk08551ycbwhno` dengan rasio luas `3,93×` GT dan `cju2ntxtdzlvu0799xl3j9pan` dengan `2,60×` GT). Karena Otsu bersifat *global thresholding*, area mukosa dengan intensitas mirip polip ikut tergabung dalam komponen terbesar.
- Sebaliknya, pada 2 citra *under-segmentation* (`cju2wtwj87kys0855kx6mddzw` dan `cju2qqn5ys4uo0988ewrt2ip2`), polip berukuran sangat besar (`140.881` dan `175.567 px²`) namun memiliki gradasi intensitas/refleksi cahaya di sebagian permukaannya sehingga hanya separuh objek yang melewati ambang Otsu (`Recall ≈ 0,46 – 0,48`).

---

## BAB VI — Kesimpulan & Saran

### 6.1 Kesimpulan
1. Dari tiga pendekatan pengolahan citra digital konvensional yang diujikan pada 25 citra polip Kvasir-SEG, **Otsu Thresholding Grayscale + Operasi Morfologi** memberikan performa terbaik (*Pixel Accuracy* rata-rata **84,16%**, *IoU* awal **0,5517**, *Dice* **0,6958**), jauh mengungguli K-Means Lab (*IoU* `0,1869–0,2271`) dan Otsu Channel Cr (*IoU* `0,4206`).
2. Tahap **pembersihan mask (*Largest Connected Component*)** efektif membuang `645` komponen *noise* (96,3% komponen mentah) dan meningkatkan rata-rata **IoU dari `0,5517` menjadi `0,6070`** (**Median `0,6348`**).
3. Berdasarkan pengelompokan 5 kategori batas IoU, **56,0% citra (14/25)** mencapai kategori **Cukup hingga Sangat Baik** (1 Sangat Baik `IoU = 0,8955`; 4 Baik `Mean = 0,8184`, `Median = 0,8224`; 9 Cukup `Mean = 0,6644`, `Median = 0,6639`), sedangkan **44,0% citra (11/25)** berada di kategori **Kurang** (`Mean = 0,4986`, `Median = 0,4990`) dan **Buruk** (`Mean = 0,2695`, `Median = 0,2695`).
4. Ekstraksi **14 fitur geometris** menunjukkan polip pada 25 sampel memiliki variasi ukuran tinggi (`Mean Area = 84.406 px²`, `CV = 59,4%`), bentuk cukup kompak (`Mean Solidity = 0,857`), proporsi seimbang (`Mean AR BBox = 1,000`), dan dimensi rata-rata `432,8 px`. Fitur bentuk global (*Solidity* dan *Aspect Ratio*) memiliki deviasi relatif terkecil terhadap *Ground Truth* (`14,2%` dan `16,3%`), sedangkan *Perimeter* memiliki deviasi terbesar (`84,6%`) akibat kontur mask Otsu yang lebih bergerigi.
5. Analisis pola error menunjukkan bahwa kegagalan pada kelompok Kurang dan Buruk paling banyak dipicu oleh ***over-segmentation*** (6 citra) akibat kesamaan intensitas polip dengan jaringan sekitar, serta ***under-segmentation*** (2 citra) akibat pencahayaan tidak merata pada polip berukuran besar.

### 6.2 Keterbatasan & Saran Pengembangan
- **Satuan pengukuran:** Seluruh fitur geometris masih dinyatakan dalam satuan **piksel** (bukan milimeter/ukuran fisik klinis) dan hanya mendeskripsikan 25 sampel uji.
- **Peningkatan prapemrosesan:** Penambahan penghapusan pantulan cahaya (*specular highlight removal*) dan peningkatan kontras lokal adaptif (misalnya *CLAHE* yang dikalibrasi) berpotensi menekan kasus *under-segmentation*.
- **Perbaikan kontur & segmentasi:** Penambahan *active contour / morphological smoothing* dapat memperhalus batas objek sehingga menurunkan selisih *Perimeter*, sementara integrasi pendekatan *adaptive thresholding* atau pembanding *deep learning* (seperti U-Net) direkomendasikan untuk penelitian lanjutan.

---

## Lampiran — Daftar Artefak Proyek

| Folder / File | Deskripsi |
| :--- | :--- |
| [`00_flowchart.mermaid`](00_flowchart.mermaid) | Diagram alur lengkap metodologi proyek |
| [`01_Preprocessing_&_Segmentasi.ipynb`](01_Preprocessing_&_Segmentasi.ipynb) | Eksperimen & perbandingan 3 metode segmentasi |
| [`02_Persiapan_Ekstraksi_Fitur.ipynb`](02_Persiapan_Ekstraksi_Fitur.ipynb) | Generasi mask biner & objek RGB final |
| [`03_Ekstraksi_Fitur_Image.ipynb`](03_Ekstraksi_Fitur_Image.ipynb) | Visualisasi tahapan *noise removal* & 6 panel fitur bentuk |
| [`03_Ekstraksi_Fitur_Tabular.ipynb`](03_Ekstraksi_Fitur_Tabular.ipynb) | Ekstraksi 14 fitur geometris ke tabel numerik |
| [`04_Hasil_Akhir_&_Kesimpulan.ipynb`](04_Hasil_Akhir_&_Kesimpulan.ipynb) | Analisis akhir, pengelompokan 5 kategori IoU, grafik, & kesimpulan |
| [`Hasil_Ekstraksi/hasil_ekstraksi_fitur_25_citra.csv`](Hasil_Ekstraksi/hasil_ekstraksi_fitur_25_citra.csv) | Tabel lengkap 14 fitur untuk 25 citra |
| [`Hasil_Ekstraksi/ringkasan_iou_per_kelompok.csv`](Hasil_Ekstraksi/ringkasan_iou_per_kelompok.csv) | Statistik IoU & nilai tengah (Mean, Median, Min–Max) per kelompok |
| [`Hasil_Ekstraksi/hasil_dikelompokkan_per_kategori.csv`](Hasil_Ekstraksi/hasil_dikelompokkan_per_kategori.csv) | Pengelompokan lengkap 25 citra berdasarkan 5 kategori IoU |
| [`Hasil_Ekstraksi/analisis_error_per_kelompok.csv`](Hasil_Ekstraksi/analisis_error_per_kelompok.csv) | Klasifikasi *over/under-segmentation* & rasio area Pred/GT |
| [`Hasil_Ekstraksi/Kelompok_Kategori/`](Hasil_Ekstraksi/Kelompok_Kategori/) | CSV, gambar overlay, dan laporan teks terpisah untuk tiap kategori |
| [`Hasil_Ekstraksi/Lampiran_Analisis/`](Hasil_Ekstraksi/Lampiran_Analisis/) | 25 teks analisis otomatis per citra + 5 gambar contoh pembahasan Bab IV |
