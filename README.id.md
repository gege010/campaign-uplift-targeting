# Pelanggan mana yang sebaiknya menerima email?

Versi lengkap: [README bahasa Inggris](README.md).

Proyek ini memakai eksperimen acak pada 64.000 pelanggan untuk menentukan email mana yang dikirim, dan apakah model mampu memilih penerima lebih baik daripada pilihan acak.

![Pembelian tambahan akibat tiap email](reports/figures/email_effect.png)

**Rekomendasi: kirim email produk pria ke semua pelanggan. Bila anggaran terbatas, pilih penerimanya secara acak.**

- Email pria menaikkan tingkat pembelian dua minggu sebesar 0,68 poin persentase (interval 95%: 0,50 sampai 0,86). Email wanita menaikkannya 0,31 poin (0,15 sampai 0,47).
- Untuk email pria, belum ada model yang terbukti lebih baik daripada pilihan acak.
- Memilih email yang berbeda untuk tiap pelanggan juga belum terbukti lebih baik daripada mengirim email pria ke semua orang. Tiga aturan sudah dicoba.
- Email wanita tidak menunjukkan dampak yang jelas pada pelanggan yang hanya pernah membeli produk pria: 0,06 poin (-0,15 sampai 0,28). Pola ini perlu diuji ulang.
- Dengan asumsi margin $30 per pembelian, email pria impas pada biaya $0,204 per email. Margin dan biaya tidak ada di dataset.

Hasil ini eksploratif. Data yang sama sudah pernah dilihat pada versi sebelumnya, jadi strategi yang menjanjikan tetap perlu eksperimen baru.

Cara menjalankan ada di [README utama](README.md#reproduce), penjelasan metode di [docs/METHODS.md](docs/METHODS.md).
