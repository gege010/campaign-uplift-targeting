# Campaign Uplift Targeting

An uplift modeling project that identifies which customers should receive a marketing campaign based on incremental impact.

## Hasil eksperimen

Dari 64.000 pelanggan [Hillstrom Email Marketing](https://www.uplift-modeling.com/en/latest/api/datasets/fetch_hillstrom.html), 456 dari 42.694 penerima email membeli dalam dua minggu (1,068%). Pada kontrol, 122 dari 21.306 pelanggan membeli (0,573%). Selisih **+0,495 poin persentase** setara dengan sekitar 50 pembelian tambahan per 10.000 email (IK bootstrap 95% sekitar 35–63).

Dua jenis email digabung sesuai proporsi eksperimen untuk mengukur dampak penugasan email dibanding tanpa email. Estimasi ini berlaku untuk campuran tersebut. [Hasil per grup](reports/arms.csv) dan [keseimbangan fitur](reports/balance.csv) menunjukkan selisih rata-rata terstandar absolut maksimum 0,0164 terhadap kontrol, dihitung dengan akar rata-rata varians kedua grup.

| T-learner | Qini uji | IK 95% | Estimasi pembelian tambahan pada cakupan 30% |
|---|---:|---:|---:|
| Regresi logistik | -0,0003 | -0,1059 hingga 0,0890 | 19,5 |
| Random forest | -0,0303 | -0,1088 hingga 0,0775 | 11,2 |
| Acak (ekspektasi) | 0 | — | 17,5 |

**Rekomendasi bisnis** — Bila anggaran membatasi jumlah email, pertahankan target acak sebagai pembanding. Kedua interval Qini mencakup nol. Selisih pada 5.760 target di atas belum cukup untuk memilih model. Uji strategi terpilih terhadap acak pada eksperimen baru dengan anggaran sama sebelum menerapkannya.

## Menjalankan secara lokal

Gunakan Python 3.11 dan PowerShell dari direktori proyek. Simulator dapat langsung membaca laporan di repo.

~~~powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run app.py --server.address localhost
~~~

Untuk melatih ulang dan memeriksa hasil, jalankan perintah berikut. Pengunduhan pertama memerlukan internet. Data disimpan di data/ dan dikecualikan dari Git.

~~~powershell
.venv\Scripts\python -m src.analysis
.venv\Scripts\python -m pytest -q
~~~

Buka [notebook](notebooks/hillstrom.ipynb) dengan kernel Python dari lingkungan proyek di Jupyter atau VS Code untuk meninjau laporan.

## Metode dan batasan

- Pembagian 70/30 distratifikasi menurut grup asli dengan seed 42. Hanya fitur sebelum kampanye yang dipakai. Kategori diubah menjadi indikator dan standardisasi dipelajari dari data latih.
- Setiap T-learner melatih satu pengklasifikasi per kondisi. Skor adalah probabilitas pembelian dengan email dikurangi probabilitas tanpa email. Skor mengestimasi efek bersyarat rata-rata. Efek kausal individu tidak dapat diamati langsung.
- [Qini](reports/qini.csv) dihitung dengan scikit-uplift pada 19.200 baris uji. Interval persentil menggunakan 300 sampel ulang baris uji. [Efek](reports/effects.csv) memakai 2.000 sampel ulang dalam tiap kondisi, menggunakan distribusi binomial yang ekuivalen untuk hasil biner. Interval menganggap model tetap dan berlaku per cakupan tanpa koreksi pencarian banyak ambang.
- Simulator mengurutkan [skor uji](reports/scores.csv) dari tertinggi lalu mengalikan jumlah target dengan selisih proporsi pembeli dalam subset tersebut. Acak menggunakan efek seluruh data uji pada jumlah target sama. Baris All memakai seluruh eksperimen, sehingga estimasinya berbeda dari acak di data uji.
- Laba tambahan = pembelian tambahan × margin per pembelian − jumlah email × biaya per email. Nilai awal $30 dan $0,05 adalah asumsi ilustratif. CSV unduhan memakai indeks baris mulai nol untuk simulasi dan tidak berisi alamat email.
