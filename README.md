# Client Selection Strategies in Federated Learning under Label Skew

**Analisis Perbandingan Strategi Seleksi Klien pada Federated Learning dengan Data Label-Skewed: Studi Simulasi menggunakan Framework Flower**

Repository ini adalah lampiran kode dan data hasil eksperimen skripsi. Isinya sistem simulasi Federated Learning (FL) berbasis [Flower](https://flower.ai/) untuk membandingkan tiga strategi seleksi klien pada FedAvg di bawah distribusi data Non-IID (label-skewed), lengkap dengan hasil mentah ke-90 eksperimen dan pipeline analisis statistiknya.

## Daftar Isi

- [Gambaran Umum](#gambaran-umum)
- [Desain Eksperimen](#desain-eksperimen)
- [Temuan Utama](#temuan-utama)
- [Struktur Repository](#struktur-repository)
- [Setup](#setup)
- [Menjalankan Eksperimen](#menjalankan-eksperimen)
- [Format Output](#format-output)
- [Analisis Hasil](#analisis-hasil)
- [Referensi](#referensi)

## Gambaran Umum

**Tiga strategi yang dibandingkan:**

| Strategi | Deskripsi | Paper acuan |
|---|---|---|
| `random` | Seleksi klien sepenuhnya acak per round | FedAvg baseline (McMahan dkk., 2017) |
| `performance` | Statistical utility berbasis loss lokal (`U(i)=\|Bi\|*sqrt(mean(Loss(k)^2))`) + bandit exploration-exploitation (staleness bonus, robustness clipping, cutoff-pool proportional sampling). Dengan `--system_hetero`, system utility `(T/t_i)^2`, pacer, dan exploration berbasis kecepatan ikut diaktifkan di atas heterogenitas perangkat tersimulasi (`src/system/device_model.py`). | Oort (Lai dkk., 2021) |
| `fairness` | Beta Reputation System (dari exact Shapley Value kontribusi klien tiap round) + virtual fairness queue (Lyapunov optimization), dikombinasikan menjadi Client Suitability Index `CSI_i = sigma*r_i + Q_i` untuk memilih top-m klien | FairFedCS (Shi dkk., 2023) |

**Non-IID disimulasikan** dengan distribusi Dirichlet berparameter Î±:

| Î± | Tingkat Skew | Keterangan |
|---|---|---|
| 0.1 | Berat | Kelas dominan rata-rata Â±65% data klien; Â±3,6 dari 10 kelas tidak dimiliki |
| 0.5 | Sedang | Kelas dominan rata-rata Â±37% data klien |
| 1.0 | Ringan | Kelas dominan rata-rata Â±29%; hampir semua klien punya seluruh kelas |

## Desain Eksperimen

**Grid final: 3 strategi Ã— 3 Î± Ã— 2 dataset Ã— 5 seed = 90 eksperimen**, semuanya dengan heterogenitas perangkat tersimulasi (`--system_hetero`).

| Dimensi | Nilai |
|---|---|
| Strategi | random, performance (Oort), fairness (FairFedCS) |
| Alpha (Dirichlet) | 0.1, 0.5, 1.0 |
| Dataset | MNIST, CIFAR-10 |
| Seed | 42, 123, 456, 789, 1024 |
| **Total** | **90 eksperimen** |

**Konfigurasi per eksperimen:**

| Parameter | Nilai |
|---|---|
| Total klien (N) | 50 |
| Klien per round (m) | 5 |
| Communication rounds (T) | 100 |
| Local epochs | 3 |
| Learning rate | 0.01 |
| Target accuracy (MNIST) | 85% |
| Target accuracy (CIFAR-10) | 70% |

> **Catatan:** nilai default CLI dan `configs/experiment_config.yaml` masih mengikuti konfigurasi awal pengembangan (10 klien, 20 round), sehingga untuk mereproduksi grid final argumen `--num_clients 50 --clients_per_round 5 --rounds 100 --system_hetero` **harus ditulis eksplisit** (lihat [Menjalankan Eksperimen](#menjalankan-eksperimen)).

**Metrik evaluasi:**

| Kode | Nama | Interpretasi |
|---|---|---|
| A1 | Global Accuracy | Akurasi model global di test set setelah round terakhir (%) |
| A_auc | Rata-rata akurasi sepanjang round | Kecepatan sekaligus stabilitas belajar (%) |
| A2 | Rounds to Target | Round pertama mencapai target accuracy |
| T | Time to Target | Waktu simulasi kumulatif sampai target tercapai (detik) |
| T_total | Total Simulated Time | Waktu simulasi seluruh 100 round (detik) |
| B1 / B1_lastK | Accuracy Std antar klien | Lebih rendah = lebih fair; B1_lastK = rata-rata 5 round terakhir |
| B2 | Gini Coefficient | Ketidakmerataan akurasi antar klien |
| B3 | Participation Fairness | Std dev jumlah seleksi per klien (lebih rendah = lebih merata) |
| B4 | Quality-weighted JFI | Metrik keadilan versi paper FairFedCS (lebih tinggi = lebih adil) |

**Analisis statistik:** ANOVA dua arah per dataset, Kruskalâ€“Wallis + Mannâ€“Whitney (koreksi Holm), korelasi Spearman A1â€“B1, Pareto frontier, ANOVA tiga arah (z-score dan rank), serta Kendall Ï„ antar-dataset.

> **CIFAR-10:** jika server resmi (`cs.toronto.edu`) tidak dapat diakses, sistem otomatis fallback ke Hugging Face Hub.

## Temuan Utama

1. **Strategi tidak memengaruhi akurasi akhir secara signifikan** (ANOVA: MNIST p = 0,419; CIFAR-10 p = 0,820).
2. **Tingkat label skew (Î±) adalah faktor paling dominan**, menjelaskan 91% variasi akurasi CIFAR-10 dan 94% variasi fairness per-klien.
3. **Oort paling efisien secara waktu**: waktu simulasi menuju target 1,3â€“3,2Ã— lebih cepat dibanding Random. Temuan ini bersyarat pada asumsi heterogenitas perangkat yang disimulasikan.
4. **Strategi sangat memengaruhi pemerataan partisipasi**, dengan urutan konsisten di semua kondisi: Random paling merata, lalu FairFedCS, lalu Oort.
5. **Tidak ada trade-off antara akurasi dan fairness per-klien**; trade-off nyata hanya muncul antara akurasi dan pemerataan partisipasi.

Angka lengkap, uji statistik, dan figure ada di `results_system/analysis_n50/` dan `notebooks/figures/results_system_n50/`.

## Struktur Repository

```
.
â”œâ”€â”€ configs/            # Konfigurasi eksperimen default (YAML)
â”œâ”€â”€ experiments/        # Entry point: prepare_data, run_single, run_batch, validate, analisis
â”œâ”€â”€ src/
â”‚   â”œâ”€â”€ client/         # Klien Flower
â”‚   â”œâ”€â”€ data/           # Loader dataset dan partisi Dirichlet
â”‚   â”œâ”€â”€ metrics/        # Evaluator metrik A/B
â”‚   â”œâ”€â”€ models/         # CNN untuk MNIST dan CIFAR-10
â”‚   â”œâ”€â”€ strategies/     # random, performance (Oort), fairness (FairFedCS)
â”‚   â”œâ”€â”€ system/         # Model heterogenitas perangkat
â”‚   â””â”€â”€ utils/          # Logger dan tracer
â”œâ”€â”€ tests/              # Unit test dan smoke test strategi
â”œâ”€â”€ notebooks/          # analysis.ipynb dan figure hasil
â”œâ”€â”€ results_system/     # Hasil mentah 90 eksperimen + ringkasan analisis
â”œâ”€â”€ requirements.txt
â””â”€â”€ setup_venv.sh
```

## Setup

Membutuhkan Python 3 dan Git.

```bash
git clone https://github.com/zpenct/client-selection-federated-learning.git
cd client-selection-federated-learning
```

### Linux / macOS / Git Bash (Windows)

```bash
python3 -m venv venv
source venv/bin/activate          # Git Bash (Windows): source venv/Scripts/activate
pip install -r requirements.txt
export PYTHONPATH="$PWD"          # wajib, ulangi di setiap terminal baru
```

### Windows PowerShell

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:PYTHONPATH = $PWD
```

### Siapkan data dan validasi (sekali saja, Â±5â€“10 menit)

```bash
python experiments/prepare_data.py --num_clients 50 --datasets mnist cifar10 --seeds 42 123 456 789 1024
python experiments/validate.py
```

## Menjalankan Eksperimen

> Pastikan virtual environment aktif dan `PYTHONPATH` sudah di-set.

### Validasi sebelum batch

```bash
python experiments/validate.py --datasets cifar10 mnist \
    --num_clients 50 --clients_per_round 5 --seeds 42 123 456 789 1024
python -m pytest tests -q
```

Tambahkan `--skip_pipeline` untuk validasi cepat tanpa smoke test pipeline.

### Grid final (90 eksperimen)

```bash
python experiments/run_batch.py --num_clients 50 --clients_per_round 5 --rounds 100 \
    --seeds 42 123 456 789 1024 --system_hetero --skip_existing
```

- Hasil tersimpan di `results_system/<strategi>_<dataset>_a<Î±>_s<seed>_n50/`.
- Bisa dicicil, misalnya `--strategies fairness --datasets cifar10`. Jika terputus, jalankan ulang perintah yang sama; `--skip_existing` melewati eksperimen yang sudah selesai. `--dry_run` menampilkan daftar tanpa menjalankan.
- Tiap klien diberi kecepatan komputasi dan bandwidth tetap (log-normal, diacak per seed, independen dari data). Durasi klien `t_i = |D_i|*E/s_i + 2*M/b_i`; durasi round = klien terpilih paling lambat.

### Satu eksperimen spesifik

```bash
python experiments/run_single.py --strategy random --dataset mnist --alpha 0.1 --seed 42 \
    --num_clients 50 --clients_per_round 5 --rounds 100 --system_hetero
```

> **Catatan runtime.** Rata-rata waktu nyata per eksperimen di CPU (MNIST / CIFAR-10): Random 10,2 / 24,7 menit, Oort 14,5 / 19,2 menit, FairFedCS 104,6 / 125,8 menit. FairFedCS paling lama karena menghitung exact Shapley Value (32 subset koalisi untuk m = 5) setiap round. Total grid Â±75 jam.

## Format Output

```
results_system/random_mnist_a0.1_s42_n50/
â”œâ”€â”€ config.json              # Parameter eksperimen
â”œâ”€â”€ device_profiles.json     # Kecepatan, bandwidth, jumlah data, dan durasi tiap klien
â”œâ”€â”€ metrics_per_round.json   # Akurasi global serta akurasi & loss per klien tiap round
â”œâ”€â”€ participation_log.json   # Jumlah seleksi kumulatif tiap klien
â””â”€â”€ final_metrics.json       # A1, A2, T, T_total, B1â€“B3, riwayat akurasi, durasi round
```

## Analisis Hasil

Hasil mentah sudah tersedia di `results_system/`, sehingga analisis dapat dijalankan ulang tanpa mengulang eksperimen.

```bash
python experiments/analyze_results.py    # default: --results_dir results_system --num_clients 50
python experiments/analysis_extra.py     # uji statistik tambahan (CSV berawalan extra_)
cd notebooks && jupyter nbconvert --to notebook --execute --inplace analysis.ipynb \
    --ExecutePreprocessor.timeout=1200
```

| Lokasi | Isi |
|---|---|
| `results_system/analysis_n50/` | Ringkasan meanÂ±std, data Pareto, ringkasan threshold fairness |
| `notebooks/figures/results_system_n50/` | Figure 01â€“16 dan semua CSV uji statistik (`extra_*.csv`, `anova_*.csv`, `summary_*.csv`) |

## Referensi

- McMahan, H. B., dkk. (2017). *Communication-Efficient Learning of Deep Networks from Decentralized Data* (FedAvg).
- Lai, F., dkk. (2021). *Oort: Efficient Federated Learning via Guided Participant Selection*.
- Shi, Y., dkk. (2023). *Fairness-Aware Client Selection for Federated Learning* (FairFedCS).
- Beutel, D. J., dkk. (2020). *Flower: A Friendly Federated Learning Framework*.
