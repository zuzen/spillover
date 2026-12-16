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

## Eksperimen GBDT pendahuluan

Tiga skrip dari PoC awal dipertahankan sebagai rekam eksperimen. Versi awal memiliki keterbatasan batas waktu informasi pada estimasi durasi dan pengisian awal gate-out. Gunakan eksperimen kohort di atas untuk evaluasi dengan cutoff yang eksplisit.

~~~bash
python -m pip install -r requirements-legacy.txt
python experiments/run_poc.py
python experiments/run_lag_ablation.py
python experiments/run_twostage_vs_unrestricted.py
~~~

Panduan [audit awal data terminal](docs/data-audit.md) menjelaskan skema dan pemeriksaan yang diperlukan sebelum studi kasus.
