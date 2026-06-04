# Smart Parking Detection - Komponen Utama Sistem

Repositori ini berisi sistem deteksi ketersediaan slot parkir mobil berbasis pengolahan citra digital dan kecerdasan buatan. Dokumentasi ini berfokus pada lima komponen inti yang membangun jalannya sistem ini:

---

## Komponen Inti

### 1. `masks/` (Masker Biner Kamera)
Folder ini menyimpan file gambar biner (hitam-putih) bernama `Mask1.png` sampai `Mask7.png`. Setiap masker mewakili sudut pandang kamera parkir tertentu.
* **Fungsi**: Masker biner ini menandai koordinat geometris dari setiap slot parkir. Area putih (nilai piksel 255) menunjukkan lokasi slot parkir yang akan dianalisis, sedangkan area hitam (nilai piksel 0) adalah latar belakang yang diabaikan.
* **Peran**: Memungkinkan sistem mendeteksi slot parkir secara dinamis melalui ekstraksi kontur luar (*external contours*) tanpa perlu menentukan koordinat manual satu per satu secara statis di dalam kode.

### 2. `train_model.py` (Pelatihan Model AI)
Script Python yang digunakan untuk melatih otak dari kecerdasan buatan sistem ini.
* **Fungsi**: 
  1. Membaca dataset potongan slot parkir kosong dan terisi.
  2. Melakukan *preprocessing* citra secara manual (Grayscale, Gaussian Blur 3x3, dan Equalization Histogram).
  3. Mengekstrak pola visual menggunakan **HOG (Histogram of Oriented Gradients)**.
  4. Melatih dan membandingkan performa klasifikasi dua jenis SVM, yaitu **LinearSVC** dan **RBF SVM**.
  5. Memilih model dengan akurasi pengujian tertinggi dan mengekspornya.

### 3. `mobil.p` (Model SVM Terlatih)
Berkas *serialized object* hasil ekspor dari proses training di `train_model.py` menggunakan pustaka `pickle`.
* **Fungsi**: Berisi bobot dan konfigurasi keputusan dari model SVM terbaik (RBF SVM) yang memiliki akurasi tinggi (mencapai **99.21%**).
* **Peran**: Berkas ini adalah "otak" siap pakai. Aplikasi web tidak perlu melakukan proses training berulang kali saat dijalankan, melainkan cukup memuat berkas ini untuk melakukan klasifikasi instan.

### 4. `app.py` (Aplikasi Antarmuka Web Flask)
Aplikasi utama berbasis web micro-framework **Flask** yang menghubungkan seluruh komponen di atas agar dapat digunakan secara interaktif oleh pengguna.
* **Alur Inferensi di `app.py`**:
  1. **Unggah Gambar**: Pengguna mengunggah foto area parkir dengan format nama tertentu (misalnya diawali `1_` untuk mencocokkan dengan `masks/Mask1.png`).
  2. **Pencocokan Masker**: Program mencari kontur slot parkir dari masker kamera yang sesuai.
  3. **Preprocessing Citra**: Setiap potongan slot parkir diproses (Grayscale, Blur, Equalization) persis seperti pada tahap training.
  4. **Prediksi Klasifikasi**: Vektor fitur HOG dari slot tersebut dikirim ke model `mobil.p` untuk diklasifikasikan sebagai **Kosong** atau **Terisi**.
  5. **Visualisasi**: Menggambar garis kontur berwarna hijau (untuk kosong) atau merah (untuk terisi) langsung pada foto parkir, lalu mengirim data statistik tersebut ke lapisan presentasi.

### 5. `templates/` (Folder Template Frontend HTML)
Folder ini berisi berkas `index.html` yang merender visualisasi halaman web utama.
* **Fungsi**: Sebagai antarmuka pengguna (*user interface* / UI) yang dirancang menggunakan tema gelap modern (*Cyberpunk/Sleek Theme*).
* **Peran**: Menampilkan statistik ketersediaan slot parkir secara dinamis (jumlah slot kosong, terisi, dan total slot) serta menampilkan gambar hasil analisis yang telah diberi kontur berwarna secara visual.

---

## 🔄 Alur Hubungan Komponen

```mermaid
graph TD
    train[train_model.py] -->|Simpan Model| model[mobil.p]
    mask[masks/] -->|Pola Geometri Slot| app[app.py]
    model -->|Prediksi Klasifikasi| app
    app -->|Render Data & Gambar| temp[templates/index.html]
```
1. **`train_model.py`** menghasilkan berkas model **`mobil.p`**.
2. **`app.py`** memuat **`masks/`** untuk mendeteksi koordinat dan memotong slot parkir individual dari foto input.
3. **`app.py`** menggunakan **`mobil.p`** untuk mengklasifikasikan status slot parkir tersebut.
4. **`app.py`** mengirim data hasil analisis dan gambar teranotasi ke berkas HTML di dalam folder **`templates/`** untuk ditampilkan ke pengguna.
