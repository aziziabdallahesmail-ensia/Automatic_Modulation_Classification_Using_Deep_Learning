# Automatic Modulation Classification (AMC) — EDA, Preprocessing & VT-CNN2 Baseline Report

**Module:** Wireless Communication Networks and Systems (ENSIA, 4th Year, Semester 1, 2026–2027)  
**Tasks Covered:** Task 1 (Dataset Exploration), Task 2 (Signal Visualization & Physical Analysis), Task 3 (Leakage-Free Preprocessing & VT-CNN2 Baseline)

## 1. Dataset Verification & Structure (Task 1)

- **Source File:** `RML2016.10a_dict.pkl` (Python Pickle (dict[(modulation, snr_db) -> np.ndarray]))
- **Exact File Size:** 640,919,653 bytes (611.229 MiB)
- **Total Observations:** 220,000 complex I/Q frames across 220 `(modulation, SNR)` blocks
- **Sample Shape & Dtype:** `[2, 128]` (`2 × 128`, I row 0, Q row 1), dtype `float32`
- **Modulation Classes (11):** `8PSK`, `AM-DSB`, `AM-SSB`, `BPSK`, `CPFSK`, `GFSK`, `PAM4`, `QAM16`, `QAM64`, `QPSK`, `WBFM`
- **SNR Levels (20):** `-20 dB` to `+18 dB` in `2 dB` steps (1,000 frames per class per SNR — perfectly balanced)
- **Data Quality Audit:** `0` NaN/Inf values; `0` exact duplicate frame groups

### 1.1 Stratified Split Integrity (70 / 15 / 15)

| Split | Frames | Fraction | Strata Covered | Frames / Stratum | Overlap With Other Splits |
|---|---:|---:|---:|---:|---:|
| `train` | 154,000 | 70.0% | 220 | 700–700 | 0 |
| `validation` | 33,000 | 15.0% | 220 | 150–150 | 0 |
| `test` | 33,000 | 15.0% | 220 | 150–150 | 0 |

## 2. Exploratory Signal Statistics & Visualizations (Task 2)

Training-split raw I/Q amplitude statistics reveal a key numerical property: `mean_I = 0.000073`, `mean_Q = -0.000618`, `std_I = 0.005811`, `std_Q = 0.006246`, and mean frame L2 norm $= 0.09664$ (`min = 0.08839`, `max = 0.28769`).

![01_dataset_and_split_balance.png](../artifacts/eda/figures/01_dataset_and_split_balance.png)

![02_signal_statistics_vs_snr.png](../artifacts/eda/figures/02_signal_statistics_vs_snr.png)

![03_time_domain_iq.png](../artifacts/eda/figures/03_time_domain_iq.png)

![04_constellation_diagrams.png](../artifacts/eda/figures/04_constellation_diagrams.png)

![05_frequency_domain_fft.png](../artifacts/eda/figures/05_frequency_domain_fft.png)

![06_all_11_classes_at_18db.png](../artifacts/eda/figures/06_all_11_classes_at_18db.png)

## 3. Preprocessing Ablation & VT-CNN2 Baseline (Task 3)

| Strategy | Epochs Run | Best Epoch | Best Val Loss | Best Val Acc (%) | Best Val Macro-F1 | Train Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| `raw` | 72 | 62 | 1.2514 | 51.05% | 0.5153 | 847.3 |
| `l2_frame` | 69 | 59 | 1.1901 | 55.00% | 0.5551 | 1078.5 |
| `rms_frame` | 52 | 42 | 1.1857 | 55.15% | 0.5654 | 631.2 |
| `channel_zscore` | 44 | 34 | 1.1939 | 54.73% | 0.5445 | 654.6 |

- **Selected Normalization:** `rms_frame` | **Test Accuracy:** 54.99% | **Macro-F1:** 0.5641 | **Parameters:** 2,830,427

![01_training_curves.png](../artifacts/baseline/figures/01_training_curves.png)

![02_normalization_comparison_val.png](../artifacts/baseline/figures/02_normalization_comparison_val.png)

![03_accuracy_and_f1_vs_snr.png](../artifacts/baseline/figures/03_accuracy_and_f1_vs_snr.png)

![04_per_class_accuracy_vs_snr.png](../artifacts/baseline/figures/04_per_class_accuracy_vs_snr.png)

![05_confusion_matrices_selected_snrs.png](../artifacts/baseline/figures/05_confusion_matrices_selected_snrs.png)

![06_confusion_matrix_overall.png](../artifacts/baseline/figures/06_confusion_matrix_overall.png)
