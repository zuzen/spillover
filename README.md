# Spillover Kongesti Antarterminal

PoC disertasi Ilmu Komputer IPB tentang spillover kongesti sisi darat pada pelabuhan peti kemas multiterminal. Fokus eksperimen adalah melihat apakah rekonstruksi Truck Turnaround Time (TTT) per kohort gate-in membantu menemukan lag prediktif saat durasi final baru diketahui pada gate-out.

Status penelitian **GO untuk pengujian metode dan audit data lapangan**. Eksperimen dalam repo menggunakan simulasi tiga terminal, dengan dan tanpa spillover yang ditanam pada generator data.

## Menjalankan PoC

Gunakan Python 3.12. Jalankan dari direktori utama repo.

~~~bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m experiments.run_cohort_poc
~~~

Hasil per seed, skenario, sumber, dan representasi tersimpan di **results/cohort_poc.csv**. Opsi **--hours**, **--seeds**, dan **--out** mengatur ukuran simulasi, replikasi, dan jalur hasil. Pengaturan bawaan menggunakan 1.600 jam dan seed 42, 137, dan 2026.

## Desain evaluasi

- **Kohort dan lag.** Satu kohort berisi kunjungan yang gate-in pada jam yang sama. Model memprediksi TTT kohort B pada jam **t+1** setelah jam **t** ditutup. Generator menanam pengaruh langsung dari A pada **t−1** ke B pada **t+1**. Itu berarti lag fitur 1 jam terhadap waktu prediksi dan jeda sumber ke target 2 jam.
- **Ketersediaan data.** Kurva survival dilatih pada snapshot kuartal awal yang mencakup sesi selesai dan kunjungan tersensor kanan. Pada setiap waktu prediksi, durasi selesai digabungkan dengan estimasi sisa durasi berdasarkan usia kunjungan dan strata beban terminal. Perkiraan sisa durasi dibatasi oleh dukungan data kalibrasi dan horizon 360 menit. Model hanya menerima label latih yang telah matang pada batas pelatihan.
- **Perbandingan.** Model ridge yang sama membandingkan gate-out, gate-out plus fitur truk aktif, rekonstruksi kohort, dan oracle retrospektif. Oracle memakai TTT final kohort sumber sebagai referensi dengan informasi lengkap. Semua varian memakai fitur lokal B, cuaca, dan rezim yang sama. Ablasi menghapus satu kelompok lag sumber dan melatih ulang model.
- **Ukuran kinerja.** CSV mencatat MAE, tambahan pengurangan MAE ketika sumber disertakan, kontras ablasi per lag, ketepatan pemulihan lag, dan galat lag dalam menit. Lag dipilih jika kontras maksimum positif dan tunggal. Terminal C dan skenario tanpa spillover digunakan sebagai kontrol. Kontras ini mengukur nilai prediktif dalam simulasi.
- **Batas interpretasi.** Simulator memakai satu keluarga proses sintetis. Fitur operasional per jam dianggap tersedia ketika jam ditutup. Hasil belum mencakup kecocokan pola sensor dan keterlambatan pencatatan pada data terminal aktual.

## Hasil sintetis awal

Dua puluh seed (1–20), masing-masing dengan 1.600 jam, diuji dalam skenario dengan dan tanpa spillover. Tabel ini merangkum terminal sumber A pada skenario dengan spillover.

| Representasi sumber A | Lag benar | Rerata MAE (menit) | Rerata penurunan MAE dari fitur A (menit) |
|---|---:|---:|---:|
| Gate-out | 0/20 | 6,709 | 2,085 |
| Gate-out + truk dalam proses | 0/20 | 6,221 | 2,573 |
| Rekonstruksi per kohort | 20/20 | 5,572 | 3,223 |
| Oracle retrospektif | 20/20 | 4,999 | 3,795 |

Untuk rekonstruksi kohort, tambahan prediktif positif terbesar pada seluruh kontrol adalah 0,107 menit. Nilai ini bersifat deskriptif dan belum menjadi ambang pengujian. Pengulangan seed mengukur kestabilan pada desain simulator yang sama.

Ulangi dengan memberikan angka **1 hingga 20** setelah **--seeds**. Lingkungan verifikasi menggunakan Python 3.12.16, NumPy 2.3.5 dan pandas 3.0.1.

## Eksperimen GBDT pendahuluan

Tiga skrip dari PoC awal dipertahankan sebagai rekam eksperimen. Versi awal memiliki keterbatasan batas waktu informasi pada estimasi durasi dan pengisian awal gate-out. Gunakan eksperimen kohort di atas untuk evaluasi dengan cutoff yang eksplisit.

~~~bash
python -m pip install -r requirements-legacy.txt
python experiments/run_poc.py
python experiments/run_lag_ablation.py
python experiments/run_twostage_vs_unrestricted.py
~~~

Panduan [audit awal data terminal](docs/data-audit.md) menjelaskan skema dan pemeriksaan yang diperlukan sebelum studi kasus.

## Spillover Lab — Research Studio V2

Buka [webapp/](webapp/README.md) untuk demonstrasi interaktif hasil penelitian V2. Mode offline: buka `webapp/index.html`. Mode model Python lokal:

~~~bash
python -m pip install -r research_v2/requirements.txt
python webapp/server.py
~~~

Buka http://127.0.0.1:8765. Data demo sintetis; tidak ada akses data operasional. Kode penelitian V2 tetap pada `research_v2/`.
