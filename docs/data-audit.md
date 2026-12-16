# Audit awal data terminal

Audit dilakukan pada data yang disetujui pengelola terminal. Simpan data operasional dan pengenal truk di penyimpanan yang disetujui. Repo ini menggunakan data sintetis.

| Pemeriksaan | Data minimum | Keluaran audit |
|---|---|---|
| Pasangan kunjungan | ID kunjungan yang konsisten, terminal, gate-in, gate-out | Cakupan pasangan, duplikat, banyak gate-out untuk satu gate-in, TTT negatif, kunjungan terbuka |
| Waktu | Timestamp kejadian, zona waktu, timestamp perekaman jika tersedia | Ketelitian timestamp, perubahan jam, selisih kejadian dan perekaman, kemungkinan rekonstruksi as-of |
| Sensor kanan | Gate-in, gate-out bila tersedia, dan cutoff ekstraksi | Proporsi aktif pada setiap cutoff, menurut usia, terminal, shift, dan jenis transaksi |
| Definisi transaksi | Single, dual, atau jenis operasional setempat | Distribusi TTT per tipe dan konsistensi definisinya antarterminal |
| Konteks operasional | Volume kedatangan, kapasitas gate per jam, yard occupancy, dan faktor bersama jika tersedia | Cakupan, waktu ketersediaan, dan kandidat kontrol untuk evaluasi antarterminal |
| Cakupan panel | Periode yang beririsan dan frekuensi agregasi | Jumlah jam valid per terminal dan pola periode yang hilang |

Kohort ditentukan dari waktu gate-in. Waktu gate-out dan keterlambatan pencatatan disimpan terpisah jika riwayat pencatatan tersedia. Saat membangun panel historis, bedakan data yang belum tercatat dari kejadian yang belum berlangsung. Sumber yang hanya menyediakan data akhir tanpa riwayat pencatatan dapat mendukung simulasi keterlambatan berbasis waktu kejadian dengan asumsi yang dinyatakan.

Ketika kunjungan belum selesai pada cutoff, umur kunjungan yang dapat digunakan adalah selisih antara cutoff dan gate-in. Untuk validasi, pilih jendela evaluasi kronologis dengan waktu yang cukup agar target TTT kohort matang dan catat kunjungan yang tetap belum lengkap. Laporkan kelayakan per terminal sebelum menyamakan skema.
