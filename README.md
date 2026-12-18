# Introduction to Machine Learning with Python

Tugas individu Pembelajaran Mesin ini mengikuti delapan bab buku *Introduction to Machine Learning with Python: A Guide for Data Scientists* karya Andreas C. Müller dan Sarah Guido. Setiap notebook memuat pembahasan teori dalam bahasa Indonesia, reproduksi kode, hasil eksekusi, dan ringkasan.

Untuk membaca hasilnya, buka judul bab pada tabel. Untuk mencoba sendiri, mulai dari Bab 1. Contoh Iris pada bab itu dipakai lagi di Bab 5 untuk menunjukkan pengaruh cara membagi data dan di Bab 8 untuk menguji transformer buatan sendiri.

## Isi notebook

| Bab | Pertanyaan yang dibahas | Hasil percobaan |
| --- | --- | --- |
| [1. Introduction](notebooks/chapter_01_introduction.ipynb) | Bagaimana empat ukuran bunga dipakai untuk mengenali spesies Iris? | Satu tetangga terdekat memprediksi 37 dari 38 bunga uji dengan benar. |
| [2. Supervised Learning](notebooks/chapter_02_supervised_learning.ipynb) | Kapan model yang lebih sederhana lebih baik pada data baru? Bab ini membandingkan k-NN, model linear, Naive Bayes, pohon, ensemble, SVM, dan jaringan saraf. | Pada data kanker, membatasi kedalaman pohon hingga empat tingkat menaikkan akurasi uji dari 93,7% ke 95,1%. |
| [3. Unsupervised Learning and Preprocessing](notebooks/chapter_03_unsupervised_learning_and_preprocessing.ipynb) | Bagaimana skala dan representasi mengubah kemiripan? PCA, NMF, dan t-SNE dibahas bersama K-Means, Ward, dan DBSCAN. | Pada foto wajah, akurasi satu tetangga naik dari 22% ke 30% setelah PCA dengan *whitening*. |
| [4. Representing Data and Engineering Features](notebooks/chapter_04_representing_data_and_engineering_features.ipynb) | Kapan kategori, interval, interaksi, transformasi logaritmik, dan seleksi fitur membantu? | Pada Citi Bike, R² uji random forest naik dari −0,04 dengan stempel waktu menjadi 0,84 dengan jam dan hari. |
| [5. Model Evaluation and Improvement](notebooks/chapter_05_model_evaluation_and_improvement.ipynb) | Bagaimana memilih model dengan validasi silang, mengatur ambang, dan membaca metrik klasifikasi serta regresi? | Tebakan kelas mayoritas mencapai akurasi 90% tanpa mendeteksi satu pun angka sembilan. |
| [6. Algorithm Chains and Pipelines](notebooks/chapter_06_algorithm_chains_and_pipelines.ipynb) | Apa akibatnya jika fitur dipilih sebelum validasi? | Pada data acak, R² validasi sebesar 0,91 berubah menjadi −0,25 setelah seleksi fitur dipindahkan ke dalam tiap lipatan. |
| [7. Working with Text Data](notebooks/chapter_07_working_with_text_data.ipynb) | Bagaimana hitungan kata, TF–IDF, n-gram, dan lematisasi mewakili ulasan film? Bagaimana LDA menemukan topik? | Regresi logistik dengan hitungan kata memprediksi 21.973 dari 25.000 ulasan uji dengan benar setelah dilatih pada 25.000 ulasan. Akurasi ujinya 87,89%. |
| [8. Wrapping Up](notebooks/chapter_08_wrapping_up.ipynb) | Apa yang perlu diuji sebelum model dipakai? | Transformer tambahan memakai parameter yang diberikan, menolak perubahan jumlah fitur, dan dapat digabung dengan regresi logistik. |

## Menjalankan percobaan

Lingkungan pengujian menggunakan Python 3.12, scikit-learn 1.7.2, dan mglearn 0.2.0. Jalankan perintah berikut dari direktori utama repositori. Contoh ini menggunakan PowerShell di Windows.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/prepare_data.py
.\.venv\Scripts\python.exe scripts/verify_notebooks.py
```

Pada Linux atau macOS, buat lingkungan dengan `python3.12 -m venv .venv` lalu gunakan `.venv/bin/python` untuk menggantikan `.\.venv\Scripts\python.exe`. Untuk menjalankan secara interaktif di VS Code, buka notebook dan pilih kernel Python dari lingkungan tersebut. Jalankan sel dari atas ke bawah.

Untuk mencoba dua bab saja, misalnya Bab 1 dan 5, gunakan perintah berikut setelah memasang dependensi. Kedua bab ini tidak memerlukan unduhan data tambahan.

```powershell
.\.venv\Scripts\python.exe scripts/verify_notebooks.py --chapter 1 5
```

Skrip pemeriksaan membuka kernel baru untuk setiap bab, memvalidasi struktur notebook, menjalankan kode, dan menyimpan keluaran ke berkas yang sama. Ringkasan eksekusi lokal tersedia di `tmp/last_execution.json`. Pada komputer pengujian, Bab 3 memerlukan sekitar 11 menit dengan tiga utas BLAS dan Bab 7 sekitar 39 menit dengan satu utas BLAS. Waktu dapat berbeda menurut perangkat dan ketersediaan data lokal.

**Hasil pemeriksaan.** Seluruh 493 sel kode dalam delapan notebook selesai dijalankan dan menghasilkan 166 gambar. Pada pengujian ulang Bab 3 dan 7, semua 144 sel kode selesai tanpa galat atau peringatan di dalam notebook. Empat model NMF untuk rekonstruksi wajah memenuhi kriteria konvergensi dalam 930–1.380 iterasi. Pada 516 citra uji, RMSE piksel turun dari 0,10357 dengan 10 komponen menjadi 0,04272 dengan 500 komponen.

## Data dan batas percobaan

- [Daftar sumber data](data/SOURCES.json) mencatat asal data, penggunaan per bab, dan nilai SHA-256 untuk berkas Boston serta arsip IMDb. Iris, Digits, dan data kanker tersedia melalui scikit-learn. Adult, Citi Bike, serta harga RAM tersedia melalui mglearn.
- `prepare_data.py` menyiapkan Labeled Faces in the Wild dan IMDb di `.cache/`. Unduhan pertama memerlukan internet. Instalasi model bahasa Inggris spaCy juga memerlukan akses ke GitHub.
- Boston Housing digunakan untuk mengulang contoh historis pada Bab 2, 4, dan 6. Fitur B dibangun dari proporsi penduduk berdasarkan ras dengan asumsi yang bermasalah. Salinan lokal mempertahankan bentuk data contoh buku.
- Bab 7 memakai seluruh 50.000 ulasan berlabel IMDb sesuai pembagian asli. Setiap bagian memuat 12.500 ulasan positif dan 12.500 ulasan negatif. Pencarian n-gram memakai lima lipatan dari 25.000 ulasan latih dan mencapai akurasi validasi 90,64%. Model LDA juga memakai seluruh ulasan latih. Khusus untuk percobaan lematisasi, buku menguji situasi dengan sedikit label. Setiap pembagian memakai 250 ulasan untuk pelatihan dan 24.750 untuk validasi di dalam korpus latih.

## Penyesuaian kode dan pemeriksaan

Kode mengikuti [notebook penulis pada revisi ea60cf6](https://github.com/amueller/introduction_to_ml_with_python/tree/ea60cf6cf791553b6cca7cf31802c68cb3798ebb). Setiap bab mencantumkan tautan sumber. Metadata `source_cell_index` menunjukkan nomor sel kode sumber mulai dari nol. Sel dengan komentar `# Adaptasi:` menjelaskan perubahan. Contoh tambahan memiliki penanda `assignment_supplement`.

| Bagian | Perubahan |
| --- | --- |
| Persiapan | Impor dari `preamble.py` diganti sel persiapan mandiri. Peta warna disesuaikan dengan Matplotlib. Fungsi pemuat Boston memakai berkas lokal. |
| Bab 2–4 | Diagram digambar dengan Matplotlib tanpa program eksternal Graphviz. Penyesuaian lain meliputi solver, inisialisasi NMF, pembacaan piksel, `sparse_output`, `get_feature_names_out`, dan urutan argumen transformer. |
| Bab 3 | Rekonstruksi menggunakan NMF dengan pembaruan multiplikatif, inisialisasi `nndsvdar`, dan toleransi 0,0001. Basis 100 komponen dipakai kembali untuk membandingkan NMF, PCA, dan K-Means pada pembagian yang sama. |
| Bab 5 | Indeks validasi bagian dalam dipetakan kembali ke data latih luar. Hasil manual diperiksa terhadap scikit-learn pada kelima lipatan. Akurasi dihitung dari prediksi kelas saat pencarian memakai ROC AUC. Sel kosong di akhir bab diisi contoh MAE, MSE, dan R². |
| Bab 6 | Skor Ridge diberi label R². Pencarian parameter dibatasi satu proses. Prediksi model terpilih dibandingkan dengan hasil pelatihan ulang. |
| Bab 7 | Hanya folder `neg` dan `pos` yang dibaca. Regresi logistik memakai liblinear. Pencarian n-gram menghitung frasa sekali, lalu memilih fitur dan mempelajari bobot TF–IDF di setiap lipatan latih. Pada pemeriksaan terpisah dengan 200 ulasan IMDb, seluruh 90 skor dan 1.906 fitur sesuai dengan implementasi acuan scikit-learn. spaCy memproses dokumen secara berkelompok. |
| Bab 8 | Transformer memeriksa jumlah fitur dan memakai parameter konstruktor. Pengujian mencakup perubahan parameter, kesalahan bentuk data, dan integrasi dengan pipeline. |

## Referensi

Müller, A. C., & Guido, S. (2017). *Introduction to Machine Learning with Python: A Guide for Data Scientists*. O’Reilly Media. ISBN 978-1-449-36941-5. [Buku](https://www.oreilly.com/library/view/introduction-to-machine/9781449369880/) dan [repositori kode penulis](https://github.com/amueller/introduction_to_ml_with_python).
