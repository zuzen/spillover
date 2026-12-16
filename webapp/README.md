# Spillover Lab — Research Studio V2

Frontend demonstrasi disertasi Agus Barlianto, Doktor Ilmu Komputer IPB. UI responsif tanpa CDN atau dependensi JavaScript eksternal. Model tetap berada di `../research_v2/` (tidak diduplikasi).

## Mode offline

Buka `webapp/index.html` langsung di Chrome, Edge, atau Firefox. Snapshot data yang tertanam sama dengan versi demo yang diserahkan: 1.200 hasil benchmark sintetis, 360 baris pembandingan arsitektur, 160 diagnostik kematangan, fixture audit, kunjungan replay dan 359 titik trace. Tidak perlu instalasi atau internet.

Enam modul: Ringkasan, Data & replay, Alur model, Eksperimen, Keandalan lag, Audit data. Mode presentasi menyembunyikan sidebar; navigasi berikutnya tersedia di toolbar. Hasil dapat diekspor sebagai CSV.

## Mode backend lokal

Dari root repository:

```bash
python -m venv .venv
# Aktifkan virtual environment sesuai OS.
python -m pip install -r research_v2/requirements.txt
python webapp/server.py
```

Buka http://127.0.0.1:8765. Di halaman Eksperimen pilih skenario dan seed lalu jalankan model. Backend menjalankan `research_v2/benchmark.py:evaluate`, T=1200. Hanya mendengarkan loopback, satu run pada satu waktu; Ctrl+C menghentikan server. Windows: jalankan `webapp/start_windows.bat`.

## Source dan regenerasi

- `template.html`: source HTML/CSS/JavaScript.
- `data.json`: snapshot hasil V2, data sintetis saja.
- `index.html`: artefak standalone; template dan snapshot digabung.
- `server.py`: API eksekusi model lokal.
- `build_data.py`, `add_forecast.py`, `build_html.py`: regenerasi.

Snapshot tersedia langsung tanpa perlu menghitung ulang 200 simulasi. CSV presisi penuh dari paket Research V2 tidak diduplikasi dalam commit ini. Untuk regenerasi, gunakan arsip hasil asli pada `research_v2/results/` atau jalankan perintah eksperimen dalam `../research_v2/README.md` (benchmark_all.csv, architecture.csv, maturity.csv, audit_fixture/terminal_quality.csv). Dari root:

```bash
python webapp/build_data.py
python webapp/add_forecast.py
python webapp/build_html.py
```

Gunakan environment yang sama dengan benchmark untuk pemeriksaan MAE trace. Snapshot JSON berisi angka ekspor frontend, bukan pengganti CSV presisi penuh penelitian.

## Batasan

Demo penelitian, bukan sistem produksi, bukan Digital Twin. Tidak ada data operasional nyata, autentikasi, atau koneksi TOS. Jangan deploy server lokal sebagai layanan publik tanpa hardening. Jangan commit data terminal mentah. Lag prediktif bukan bukti kausalitas; bootstrap bersifat diagnostik. Eksperimen utama A→B; audit empiris masih pending. UI dan API pada paket awal telah diuji terpisah; integrasi repository mempertahankan UI/snapshot yang identik dan mengubah path model ke direktori bersama.
