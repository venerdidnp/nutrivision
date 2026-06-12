# NutriPortion: Vision-Based Carb & Portion Equivalent Planner

NutriPortion adalah aplikasi berbasis web yang dirancang untuk membantu pengguna merencanakan asupan nutrisi dan memperkirakan ekuivalen porsi makanan (sumber karbohidrat utama) menggunakan kecerdasan buatan. Sistem ini mengintegrasikan **Streamlit** untuk antarmuka pengguna dan **YOLOv8** untuk mendeteksi makanan secara real-time dari kamera atau unggahan gambar.

## Fitur Utama

- **Deteksi Makanan Otomatis**: Mendeteksi berbagai jenis makanan menggunakan model YOLOv8 (COCO dataset subset makanan seperti apel, pisang, sandwich, jeruk, brokoli, wortel, hot dog, pizza, donat, dan kue).
- **Logika Fallback Pintar**: Jika makanan tidak terdeteksi otomatis, pengguna dapat memilih jenis makanan secara manual dari basis data yang tersedia.
- **Kalkulator Nutrisi Real-time**: Menghitung kalori, karbohidrat, protein, dan lemak berdasarkan estimasi berat porsi yang dimasukkan oleh pengguna.
- **Ekuivalensi Porsi Karbohidrat**: Menghitung secara otomatis porsi ekuivalen dari berbagai makanan pokok karbohidrat (seperti Nasi Putih, Kentang Rebus, Roti Tawar, Oatmeal, dan Ubi Rebus) untuk menyamai jumlah kalori makanan yang dideteksi.
- **Dashboard Interaktif**: Antarmuka bersih, cepat, dan responsif menggunakan Streamlit.

## Stack Teknologi

- **Bahasa**: Python 3.10+
- **Framework Web**: Streamlit
- **Model ML/DL**: Ultralytics YOLOv8 (yolov8n.pt)
- **Pengolahan Gambar**: OpenCV, Pillow (PIL), NumPy
- **Analisis Data**: Pandas

## Persiapan Instalasi

Ikuti langkah-langkah di bawah ini untuk menjalankan aplikasi ini di komputer lokal Anda:

### 1. Kloning Repositori
```bash
git clone <url-repositori-anda>
cd "NutriVision Vision-Based Carb & Portion Equivalent Planner"
```

### 2. Buat Virtual Environment
Disarankan untuk menggunakan virtual environment agar dependensi tidak bertabrakan dengan project lain.
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Instal Dependensi
```bash
pip install -r requirements.txt
```

### 4. Jalankan Aplikasi
Jalankan perintah berikut untuk menjalankan server pengembangan Streamlit:
```bash
streamlit run app.py
```
Aplikasi akan otomatis terbuka di peramban (browser) Anda pada alamat `http://localhost:8501`.

## Struktur File
```text
├── app.py             # File utama aplikasi Streamlit (Logika UI & ML Pipeline)
├── requirements.txt   # Daftar library/dependensi Python yang dibutuhkan
├── yolov8n.pt         # Bobot model YOLOv8 (diunduh otomatis jika belum ada)
└── README.md          # Dokumentasi proyek
```
