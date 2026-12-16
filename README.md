# tubes-ML-NutriMatch
# NutriMatch : Sistem Rekomendasi Diet Menggunakan Machine Learning

Nama Anggota Kelompok :
1. Alliyah Salsabila (NIM 123140014)
2. Nadya Shafwah Yusuf (NIM 123140167)
3. Atika Adelia(NIM 123140172)

# 🥗 NutriMatch — Sistem Rekomendasi Diet Berbasis Machine Learning

📱Link Sistem : https://atika-adelia-tubes-ml-nutrimatch-nutrimatch-appapp-kxp6jl.streamlit.app/ 

NutriMatch merupakan proyek **Tugas Besar Machine Learning** yang dikembangkan sebagai aplikasi rekomendasi diet berbasis machine learning. Proyek ini menyediakan antarmuka web menggunakan Streamlit untuk mengakses fitur rekomendasi diet, melihat performa model, dan membaca informasi mengenai model yang digunakan.

> **Catatan dokumentasi:** README ini disusun berdasarkan struktur proyek dan potongan kode aplikasi yang telah terlihat. Rincian dataset, tahapan preprocessing, fitur input, pembagian data, konfigurasi eksperimen, serta hasil evaluasi perlu disesuaikan dengan isi notebook dan kode training sebelum dipublikasikan sebagai dokumentasi final.

## Fitur Dashboard

- **Rekomendasi Diet** — halaman aplikasi untuk menjalankan fitur rekomendasi diet.
- **Performa Model** — halaman untuk menampilkan informasi performa model.
- **Tentang Model** — halaman yang menjelaskan model machine learning yang digunakan.
- **Antarmuka Streamlit** — aplikasi web dengan navigasi ant halaman dan tata letak lebar.

## Model Machine Learning

Aplikasi NutriMatch menggunakan pendekatan machine learning untuk mendukung sistem rekomendasi diet. Keterangan pada antarmuka aplikasi menyebutkan penggunaan **Random Forest**.

Detail implementasi model—termasuk target prediksi, fitur yang digunakan, proses pelatihan, hyperparameter, skema validasi, dan metrik evaluasi—sebaiknya merujuk pada notebook `NutriMatch_TugasBesar_revisi.ipynb` dan modul pendukung di dalam repository. README ini tidak mencantumkan nilai performa karena hasil eksperimen belum dapat diverifikasi dari berkas sumber pada sesi penyusunan ini.

## Struktur Repository

Struktur berikut mengikuti file dan folder yang terlihat pada proyek:

```text
tubes-ML-NutriMatch/
└── nutrimatch-app/
    ├── artifacts/                     # Folder artefak/model aplikasi
    ├── views/
    │   ├── rekomendasi.py              # Halaman rekomendasi diet
    │   ├── performa.py                 # Halaman performa model
    │   └── tentang.py                  # Halaman informasi model
    ├── app.py                          # Entry point aplikasi Streamlit
    ├── utils.py                        # Fungsi utilitas yang digunakan aplikasi
    ├── requirements.txt                # Daftar dependency Python
    └── NutriMatch_TugasBesar_revisi.ipynb  # Notebook pengerjaan proyek
```

**Keterangan:** isi folder `artifacts/` dan detail fungsi di dalam `utils.py` perlu dicocokkan dengan file aktual. Folder `.venv/` dan `__pycache__/` merupakan folder lokal/runtime sehingga tidak perlu dimasukkan ke repository.

## Teknologi yang Digunakan

Komponen yang terlihat pada aplikasi dan proses instalasi proyek:

- **Python** — bahasa pemrograman utama.
- **Streamlit** — framework untuk membangun aplikasi web.
- **scikit-learn** — pustaka machine learning; log deployment yang terlihat menggunakan `scikit-learn==1.6.1`.
- **Plotly** — visualisasi interaktif.
- **Joblib** — pemuatan/penyimpanan artefak model.
- **Jupyter Notebook** — lingkungan pengerjaan dan dokumentasi eksperimen.

Daftar dependency lengkap tetap mengacu pada `nutrimatch-app/requirements.txt`.

## Menjalankan Aplikasi Secara Lokal

### 1. Clone repository

```bash
git clone https://github.com/Atika-Adelia/tubes-ML-NutriMatch.git
cd tubes-ML-NutriMatch
```

### 2. Masuk ke folder aplikasi

```bash
cd nutrimatch-app
```

### 3. Buat virtual environment

Disarankan menggunakan Python 3.13 untuk konfigurasi deployment yang menggunakan scikit-learn 1.6.1.

**macOS / Linux**

```bash
python3.13 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell)**

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
```

### 4. Perbarui pip dan instal dependency

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Pastikan dependency yang diimpor aplikasi—termasuk `streamlit`, `plotly`, dan `joblib`—tercantum di `requirements.txt`. Jika belum ada, tambahkan nama package yang diperlukan ke file tersebut, lalu jalankan kembali perintah instalasi.

### 5. Jalankan aplikasi

```bash
streamlit run app.py
```

Setelah server berjalan, buka alamat lokal yang ditampilkan di terminal (umumnya `http://localhost:8501`). Untuk menghentikan aplikasi, tekan `Control + C` pada terminal.

##  Notebook dan Eksperimen

Notebook pengerjaan yang terlihat pada repository:

```text
nutrimatch-app/NutriMatch_TugasBesar_revisi.ipynb
```

Notebook tersebut menjadi rujukan untuk membaca detail analisis dan eksperimen. Sebelum README final diterbitkan, lengkapi bagian ini berdasarkan notebook dengan informasi berikut:

1. Asal, ukuran, dan deskripsi dataset.
2. Daftar fitur dan variabel target.
3. Tahapan exploratory data analysis dan preprocessing.
4. Algoritma/model yang benar-benar diuji serta konfigurasi eksperimennya.
5. Skema pembagian data atau validasi.
6. Metrik evaluasi dan hasil pada data pengujian.
7. Artefak model yang digunakan oleh aplikasi.

---

**NutriMatch — Tugas Besar Machine Learning**
