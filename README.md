# IF5152 Reproducibility Project: Track E1 (Quantization & ONNX)

Replikasi skala kecil dari **Jacob et al., "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference", CVPR 2018** ([arXiv:1712.05877](https://arxiv.org/abs/1712.05877)).

- Nama: **Jessica Allen**
- NIM: 13523059
- Laporan: [`report.pdf`](report.pdf)

## Ringkasan

Membandingkan **FP32 vs PTQ vs QAT (INT8)** pada ResNet-18 dan MobileNetV2, lalu mengekspor ke ONNX Runtime (CPU) dan mengukur akurasi, ukuran file, dan latensi.

- **Data:** [Imagenette](https://github.com/fastai/imagenette) (10 kelas, versi 160 px, 3.925 gambar validasi), diunduh otomatis lewat `torchvision.datasets.Imagenette`.
- **Model:** ResNet-18 dan MobileNetV2, di-fine-tune 5 epoch dari bobot ImageNet.
- **Catatan skala:** dataset, cara pelatihan, dan perangkat berbeda dari paper, sehingga angka tidak dibandingkan langsung. Yang dibandingkan adalah arah efek dan mekanismenya.

## Hasil utama

| Temuan | Hasil |
|---|---|
| Ukuran file PTQ | turun sekitar 4× (ResNet-18: 44,7 → 11,2 MB, MobileNetV2: 8,9 → 2,4 MB) |
| Kernel INT8 dijalankan | graf ORT memuat 52 (MobileNetV2) dan 20 (ResNet-18) `QLinearConv` |
| Latensi PTQ (CPU, 1 thread) | sekitar 1,2× (MobileNetV2) dan 1,2-1,8× (ResNet-18) lebih cepat |
| MobileNetV2: penurunan akurasi vs FP32 | PTQ 0,77 ± 0,03 poin, QAT 0,17 ± 0,13 poin (simulasi, 3 seed) |
| ResNet-18 | tidak ada selisih PTQ vs QAT yang dapat dibedakan dari noise |
| Layer paling sensitif (MobileNetV2) | lima teratas semuanya depthwise, 15 dari 53 layer punya rasio rentang antar channel > 100× |
| Ekspor QAT ke ONNX | gagal karena 42 entri non-tensor di `state_dict` (diperbaiki, per-tensor) dan operator `quantize_per_channel` tidak didukung opset 13 (per-channel tidak terselesaikan) |
| PTQ per-channel di ORT lebih buruk | dipulihkan oleh `reduce_range=True` (MobileNetV2: 94,98 → 96,10), dugaan saturasi kernel didukung, belum terbukti |

Detail, batasan, dan analisis akar masalah ada di [`report.pdf`](report.pdf).

## Struktur repositori

```
.
├── README.md
├── report.pdf
├── requirements.txt
├── notebooks/            # notebook Colab dengan output tersimpan
│   ├── 01_env_audit_fp32_baseline.ipynb
│   ├── 02_ptq_onnx.ipynb
│   ├── 03_qat.ipynb
│   ├── 04_benchmark_sensitivity.ipynb
│   ├── 05_diagnostics.ipynb
│   └── 06_multiseed.ipynb
└── results/              # tabel, log, dan gambar hasil eksperimen
    └── figures/
```

## Cara mereproduksi

Semua notebook dijalankan di Google Colab dan menyimpan keluaran ke Google Drive. Path dasar diatur di sel pertama tiap notebook (`BASE`), ubah sesuai Drive pribadi. Jalankan secara **berurutan**:

| Notebook | Isi | Runtime |
|---|---|---|
| `01_env_audit_fp32_baseline` | audit lingkungan, fine-tune FP32 | GPU (T4) |
| `02_ptq_onnx` | ekspor ONNX, PTQ di ONNX Runtime | CPU |
| `03_qat` | pelatihan QAT (ekspor ONNX gagal, dibiarkan sebagai bukti) | GPU (T4) |
| `04_benchmark_sensitivity` | latensi CPU, op census, sensitivitas layer | GPU (T4) |
| `05_diagnostics` | diagnosis ekspor QAT, kontrol FP32, ablasi `reduce_range` | GPU (T4) |
| `06_multiseed` | perbandingan PTQ vs QAT pada seed 43 dan 44 | GPU (T4) |

Seed utama 42, notebook 06 menambah seed 43 dan 44. Versi paket tercatat di `results/env_audit.json`: PyTorch 2.14.1, ONNX Runtime 1.32.0, Python 3.13. Waktu tiap notebook sekitar 10-60 menit.

## Catatan

- **Dataset, checkpoint (`*.pt`), dan model ONNX tidak disertakan** (batas ukuran GitHub). Dataset diunduh otomatis saat notebook dijalankan, checkpoint dan ONNX dibuat ulang oleh notebook.
- Model QAT dari notebook 03 tidak disimpan, sehingga QAT dilatih ulang di notebook 05 dengan perbaikan ekspor.
- Latensi diukur pada CPU Colab yang dipakai bersama (berisik) dan bukan ARM seperti di paper.
- Kalibrasi `Percentile` pada ablasi PTQ gagal karena error internal ONNX Runtime 1.32, hasilnya dicatat sebagai tidak teruji.

## Referensi

B. Jacob et al., *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*, CVPR 2018.