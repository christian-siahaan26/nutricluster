# NutriCluster - Notebook Penelitian Bab IV

Paket ini memisahkan proses penelitian menjadi empat Jupyter Notebook.

## Urutan menjalankan
1. `01_data_understanding.ipynb`
2. `02_data_preparation.ipynb`
3. `03_pemilihan_cluster.ipynb`
4. `04_training_model_final.ipynb`

Jalankan setiap cell secara berurutan menggunakan `Shift + Enter` di VS Code.

## Persiapan
- Letakkan/buka seluruh file dalam satu folder proyek.
- Pastikan `nutrition.csv` berada di folder yang sama dengan notebook.
- Pilih kernel Python dari virtual environment proyek.
- Instal dependensi notebook jika belum tersedia:
  `python -m pip install ipykernel jupyter pandas numpy scikit-learn joblib matplotlib`

## Hasil keluaran
Notebook 02 menghasilkan:
- `artifacts/preparation/foods_clean.csv`
- `artifacts/preparation/features_log1p.csv`
- `artifacts/preparation/features_scaled.csv`
- `artifacts/preparation/preparation_metadata.json`

Notebook 03 menghasilkan:
- `artifacts/cluster_selection/evaluation.csv`
- `artifacts/cluster_selection/cluster_selection.json`

Notebook 04 menghasilkan:
- `artifacts/k3/kmeans_pipeline.joblib`
- `artifacts/k3/foods_clustered.csv`
- `artifacts/k3/evaluation.csv`
- `artifacts/k3/cluster_profile.csv`
- `artifacts/k3/metadata.json`

## Kesamaan dengan implementasi Python sebelumnya
Notebook menggunakan aturan pembersihan dan konfigurasi model yang sama dengan implementasi NutriCluster:
- fitur: calories, proteins, fat, carbohydrate
- basis: per 100 gram
- transformasi: log1p
- standardisasi: StandardScaler
- KMeans: random_state=42, n_init=20
- evaluasi K: 2 sampai 10
- silhouette dihitung pada seluruh data
- ambang minimum ukuran cluster: 2% jika tersedia
- pemilihan: silhouette tertinggi, DBI terendah sebagai tie-break, lalu K terkecil

Dengan dataset yang sama, hasil yang diharapkan adalah 1.342 makanan setelah cleaning dan K=3.

## Catatan penting tentang Streamlit
Notebook menggantikan alur analisis dan training model dari `train_model.py`. Namun:
- `app.py` tetap harus berupa file Python karena Streamlit menjalankan aplikasi dari file `.py`.
- `nutrition_model.py` tetap dibutuhkan oleh `app.py` untuk fungsi profil pengguna dan rekomendasi.
- Jangan menghapus kedua file tersebut.
- Notebook 04 membuat artefak `artifacts/k3` yang dibaca oleh website.

Notebook ini untuk eksperimen dan dokumentasi penelitian. Jalankan seluruh cell dari awal jika kernel di-restart.
