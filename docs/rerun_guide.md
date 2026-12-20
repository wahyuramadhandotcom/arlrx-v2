# Panduan *run* ulang untuk penulis pendamping

Untuk penulis pendamping yang menjalankan ulang uji konfirmasi Studi 2 di komputernya sendiri (D20 butir f). Hasilnya dipakai untuk mengecek bahwa angka dari komputer penulis utama dapat diulang di komputer lain. *Run* ulang ini tidak wajib (D23); bila tidak ada penulis pendamping yang menjalankannya, naskah tidak mengklaim reproduksi independen.

## Kapan disebut "independen"

*Run* ulang hanya dicantumkan sebagai *run* ulang independen, dan sebagai peran Anda di naskah, bila:
1. Anda sendiri yang menjalankannya, di komputer Anda sendiri;
2. kodenya diambil dari *tag* `prereg-v2` dan tidak diubah sama sekali;
3. data konfirmasi diunduh oleh skrip di komputer Anda, bukan disalin dari penulis lain.

## Yang diperlukan

- Windows 10 atau 11, 64-bit, dengan sambungan internet. Disarankan ruang disk kosong minimal 15 GB (perkiraan, untuk paket Python, data, dan hasil).
- **Python 3.10.11** dari python.org (*Windows installer 64-bit*). Saat memasang, centang "py launcher". Versi lain tidak dipakai, karena hasil model berbasis pohon bergantung pada versi.
- **Git** untuk Windows.
- Akses ke repositori `wahyuramadhandotcom/arlrx-v2` (terbuka sesudah `prereg-v2`).
- Lama: langkah 0 sekitar 1 jam. Lama langkah 1 diumumkan bersama `prereg-v2`.

## Langkah 0: lingkungan, data, pemeriksaan kode

Buka *Command Prompt*, lalu:
```
git clone --branch prereg-v2 https://github.com/wahyuramadhandotcom/arlrx-v2.git
cd arlrx-v2
tools\r0_rerun_setup.bat <nama-belakang-anda>
```
Skrip ini meng-*clone* kode studi sebelumnya pada *tag* `results-v1`, memasang paket dengan versi yang dipatok, dan mengunduh ketiga *dataset* konfirmasi dari sumber aslinya. Setiap berkas dicek dengan SHA-256 terhadap *checksum* yang terdaftar; berkas yang berbeda ditolak. Sesudah itu skrip menjalankan pemeriksaan kode dengan data sintetis. Hasilnya ada di `results\rerun_<nama>\`.

## Langkah 1: uji konfirmasi

```
tools\r1_rerun_confirm.bat <nama-belakang-anda> [jam]
```
Bisa dihentikan (Ctrl+C) dan dilanjutkan dengan perintah yang sama. Angka `[jam]` membatasi lama satu sesi. Di akhir, skrip membandingkan hasil Anda dengan hasil komputer penulis utama dan menulis perbandingannya ke folder yang sama.

## Aturan

- Jangan mengubah berkas apa pun di `src\` atau `tools\`. Bila ada galat, kirim isi `last_failure.txt` dan layar terakhir ke penulis korespondensi; jangan memperbaikinya sendiri.
- Data tidak boleh disebarkan. DFF (Kilts Center for Marketing, Chicago Booth) hanya untuk penelitian akademik dan wajib disebut sumbernya; IRPD dan SPR berlisensi CC BY 4.0.
- Kirim folder `results\rerun_<nama>\` (di-*zip*) ke penulis korespondensi sesudah setiap langkah. Penulis utama menyimpannya di repositori pada `results\coauthor_reruns\<nama>\`.

## Catatan

Model berbasis pohon hanya identik bit demi bit bila sistem operasinya sama. Karena itu perbandingan memakai batas toleransi yang ditetapkan di `prereg-v2`, bukan kesamaan persis.

Penulis korespondensi: Wahyu Ramadhan, wahyu@uinmataram.ac.id.
