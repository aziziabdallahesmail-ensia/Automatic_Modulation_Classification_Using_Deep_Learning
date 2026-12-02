# Week 10 Intermediate Progress Report: Automatic Modulation Classification Using Deep Learning on RML2016.10a

**Institution:** The National School of Artificial Intelligence (ENSIA) — Intelligent Systems Engineering Department (4th Year, Semester 1, 2026–2027)  
**Course:** Wireless Communication Networks and Systems  
**Teaching Team:** Dr. Amir Djouama (Coordinator), Dr. Sahraoui Yacine, Dr. Hakim Tayakout, Dr. Nadira Benmedakhene  
**Scope:** Tasks 1–3 — Dataset Verification & EDA, Signal Visualization & Physical Interpretation, Leakage-Free Preprocessing, and Reference `VT-CNN2` Baseline

---

## Executive Summary

This report documents the experimental foundation completed for the Week 10 Intermediate Assessment of the Automatic Modulation Classification (AMC) project. We verified the DeepSig **RadioML `RML2016.10a`** benchmark (`220,000` complex baseband frames of shape `2 × 128` across `11` modulations and `20` SNRs from `-20 dB` to `+18 dB`), audited data integrity (`0` non-finite entries, `0` duplicate frames), and built a deterministic, jointly stratified **70% / 15% / 15%** (`154,000 / 33,000 / 33,000`) split with zero sample-ID overlap.

Quantitative Exploratory Data Analysis (EDA) uncovered a critical numerical characteristic: raw `I/Q` frames exhibit very small amplitudes (`std_I = 0.005811`, `std_Q = 0.006246`, mean frame L2 norm $= 0.09664$). Guided by this finding, we evaluated four normalization strategies strictly on the **validation split** (`raw`, `l2_frame`, `rms_frame`, `channel_zscore` fitted on train only). Per-frame RMS normalization (`rms_frame`) improved validation accuracy from `51.05%` (`raw`) to **`55.15%`** while cutting convergence from `72` to `52` epochs. Evaluated once on the untouched test split (`33,000` frames), the reference `VT-CNN2` model (`2,830,427` parameters) achieved **`54.99%` overall accuracy**, **`0.5641` Macro-F1**, and **`83.03%` accuracy at `+10 dB`** (`82.18%` at `+18 dB`).

### End-to-End Experimental Pipeline

```mermaid
flowchart LR
    A["Raw Pickle<br/>RML2016.10a_dict.pkl<br/>(220,000 x 2 x 128)"] --> B["Stratified 70/15/15 Split<br/>by (Modulation, SNR)<br/>Zero Overlap Audit"]
    B --> C["Train (70%): 154,000<br/>EDA + Fit LabelMap &<br/>IQNormalizer"]
    B --> D["Validation (15%): 33,000<br/>Normalization Ablation &<br/>Early Stopping (p=10)"]
    B --> E["Test (15%): 33,000<br/>Untouched Until<br/>Single Final Eval"]
    C --> F["VT-CNN2 Baseline<br/>2,830,427 Params<br/>(rms_frame)"]
    D --> F
    F --> E
    E --> G["Metrics & Diagnostics<br/>54.99% Acc | 0.5641 F1<br/>SNR Curves & CMs"]
```

---

## 1. Dataset Setup, Verification & Structure (Task 1)

### 1.1 File Verification & Dataset Specifications

Following Section 3.1 of the project specification, the downloaded dataset was verified directly from disk (`RML2016.10a_dict.pkl` acquired via KaggleHub mirror of DeepSig RadioML 2016.10a [1]):

| Property | Verified Value |
|---|---|
| **File Name & Format** | `RML2016.10a_dict.pkl` — Python Pickle (dict[(modulation, snr_db) -> np.ndarray]) |
| **Exact File Size** | `640,919,653` bytes (`611.229 MiB`) |
| **Total Observations** | `220,000` frames across `220` `(modulation, SNR)` blocks |
| **Frames per Block** | `1,000` frames per `(modulation, SNR)` pair (uniformly balanced) |
| **Frame Shape & Dtype** | `[2, 128]` (`2 × 128`: row 0 = `I`, row 1 = `Q`), `float32` |
| **Modulation Classes (11)** | `8PSK`, `AM-DSB`, `AM-SSB`, `BPSK`, `CPFSK`, `GFSK`, `PAM4`, `QAM16`, `QAM64`, `QPSK`, `WBFM` |
| **SNR Range (20 levels)** | `-20 dB` to `+18 dB` in `2 dB` increments |
| **Integrity Checks** | `0` NaN/Inf values; `0` exact duplicate frame groups |

### 1.2 Class Balance & Stratified 70 / 15 / 15 Split Audit

| Split | Frames | Fraction | Strata Covered | Frames / Stratum | Overlap With Other Splits | Finite |
|---|---:|---:|---:|---:|---:|---|
| `train` | 154,000 | 70.0% | 220 | 700–700 | 0 | Yes |
| `validation` | 33,000 | 15.0% | 220 | 150–150 | 0 | Yes |
| `test` | 33,000 | 15.0% | 220 | 150–150 | 0 | Yes |

![Dataset Class-by-SNR Distribution and Stratified Split Balance](../artifacts/eda/figures/01_dataset_and_split_balance.png)
*Figure 1: Uniform 1,000-frame-per-stratum distribution across all 11 modulations × 20 SNRs (left) and verified 70/15/15 stratified train/validation/test partition (right).*

### 1.3 Physical & Signal-Processing Foundations (Task 1 Questions)

1. **What information is represented by the $I$ and $Q$ components?**  
   A modulated passband RF waveform $s(t) = A(t)\cos(2\pi f_c t + \phi(t))$ is down-converted at the receiver into complex baseband $z[n] = I[n] + jQ[n] = A[n]e^{j\phi[n]}$. $I[n]$ (in-phase) captures the cosine projection and $Q[n]$ (quadrature) captures the orthogonal $-\sin$ projection. Together they encode instantaneous envelope amplitude $A[n] = \sqrt{I[n]^2 + Q[n]^2}$ and instantaneous phase $\phi[n] = \operatorname{atan2}(Q[n], I[n])$.
2. **Why are complex baseband samples useful for modulation recognition?**  
   Digital and analog modulations encode information in phase (`BPSK`, `QPSK`, `8PSK`), amplitude (`PAM4`, `AM-DSB`), joint amplitude-phase constellations (`QAM16`, `QAM64`), or instantaneous frequency $d\phi/dt$ (`CPFSK`, `GFSK`, `WBFM`). Complex $I/Q$ samples preserve relative phase polarity and positive/negative spectral asymmetry (critical for distinguishing `AM-SSB` from `AM-DSB` or higher-order PSK/QAM).
3. **What does the SNR represent?**  
   The Signal-to-Noise Ratio $\text{SNR}_{\text{dB}} = 10\log_{10}(P_{\text{signal}} / P_{\text{noise}})$ measures the ratio of desired signal power to additive channel noise power. At $-20\text{ dB}$, noise power is $100\times$ signal power; at $0\text{ dB}$, they are equal; at $+18\text{ dB}$, signal power exceeds noise by $\approx 63\times$.
4. **Why does the dataset contain observations at different SNR values?**  
   Real wireless receivers operate across widely varying link budgets, fading, and interference conditions. Evaluating from $-20\text{ dB}$ to $+18\text{ dB}$ reveals each classifier's waterfall curve, noise-floor breakdown threshold, and high-SNR ceiling.

---

## 2. Signal Visualization & Exploratory Analysis (Task 2)

### 2.1 Quantitative Signal-Processing Statistics (Training Split Only)

Computing statistics strictly on `train.npz` (`154,000` frames) prevents any test-set peeking. Globally, raw `I` and `Q` values have `mean_I = 0.000073`, `mean_Q = -0.000618`, `std_I = 0.005811`, `std_Q = 0.006246`, and frame L2 norm $= 0.09664 \pm 0.00510$ (`min = 0.08839`, `max = 0.28769`).

| SNR (dB) | Mean L2 Norm | Std(I) | Std(Q) | Mean PAPR (dB) | Excess Kurtosis (I) | Norm. $|C_{40}|$ | Spectral Flatness |
|---:|---:|---:|---:|---:|---:|---:|---:|
| -20 | 0.10003 | 0.00619 | 0.00625 | 7.53 | 0.127 | 0.409 | 0.564 |
| -14 | 0.10002 | 0.00618 | 0.00624 | 7.51 | 0.121 | 0.405 | 0.561 |
| -10 | 0.09981 | 0.00612 | 0.00621 | 7.40 | 0.084 | 0.401 | 0.538 |
| -6 | 0.09925 | 0.00589 | 0.00610 | 7.08 | -0.013 | 0.392 | 0.472 |
| -2 | 0.09752 | 0.00534 | 0.00569 | 6.26 | -0.223 | 0.423 | 0.345 |
| +0 | 0.09586 | 0.00501 | 0.00535 | 5.58 | -0.373 | 0.474 | 0.274 |
| +4 | 0.09379 | 0.00458 | 0.00494 | 4.23 | -0.561 | 0.574 | 0.181 |
| +10 | 0.09335 | 0.00439 | 0.00480 | 3.26 | -0.649 | 0.571 | 0.139 |
| +14 | 0.09337 | 0.00432 | 0.00479 | 3.08 | -0.663 | 0.572 | 0.133 |
| +18 | 0.09343 | 0.00431 | 0.00479 | 3.02 | -0.678 | 0.576 | 0.123 |

| Modulation | Family | Mean L2 Norm | Mean PAPR (dB) | Excess Kurtosis (I) | Norm. $|C_{40}|$ | Spectral Flatness |
|---|---|---:|---:|---:|---:|---:|
| `AM-DSB` | Analog AM | 0.09436 | 4.51 | 0.105 | 0.292 | 0.550 |
| `AM-SSB` | Analog AM | 0.10002 | 7.52 | 0.132 | 0.407 | 0.565 |
| `WBFM` | Analog FM | 0.09438 | 4.51 | -0.023 | 0.433 | 0.469 |
| `CPFSK` | FSK | 0.09461 | 4.76 | -0.490 | 0.307 | 0.294 |
| `GFSK` | FSK | 0.09451 | 4.64 | -0.236 | 0.621 | 0.303 |
| `PAM4` | PAM | 0.10105 | 6.31 | -0.362 | 0.671 | 0.243 |
| `8PSK` | PSK | 0.09616 | 5.51 | -0.418 | 0.360 | 0.294 |
| `BPSK` | PSK | 0.09743 | 5.77 | -0.489 | 0.814 | 0.293 |
| `QPSK` | PSK | 0.09620 | 5.50 | -0.451 | 0.477 | 0.291 |
| `QAM16` | QAM | 0.09713 | 5.68 | -0.408 | 0.453 | 0.222 |
| `QAM64` | QAM | 0.09719 | 5.62 | -0.417 | 0.473 | 0.178 |

![Signal Processing Statistics Across SNR Levels](../artifacts/eda/figures/02_signal_statistics_vs_snr.png)
*Figure 2: Frame L2 energy norm, PAPR, in-phase excess kurtosis, and spectral flatness vs. SNR across all 11 modulations in the training split.*

### 2.2 Time-Domain, Constellation & Frequency-Domain Visualizations

We selected 9 representative modulations covering **PSK** (`BPSK`, `QPSK`, `8PSK`), **QAM** (`QAM16`, `QAM64`), **PAM** (`PAM4`), **FSK** (`GFSK`), **Analog AM** (`AM-DSB`), and **Analog FM** (`WBFM`) across `SNR ∈ {-10, 0, +10, +18} dB`, plus a complete 11-class gallery at `+18 dB` (median-energy representative frames):

![Time-Domain Baseband I and Q Waveforms](../artifacts/eda/figures/03_time_domain_iq.png)
*Figure 3: Overlaid time-domain $I[n]$ (blue) and $Q[n]$ (orange) waveforms across 9 representative modulations and 4 SNR levels.*

![I/Q Constellation Diagrams](../artifacts/eda/figures/04_constellation_diagrams.png)
*Figure 4: $Q$ vs. $I$ constellation plots (8 frames per cell in teal + highlighted median frame in dark slate) across 9 modulations and 4 SNRs.*

**FFT Settings (Figure 5):** Each 128-sample complex frame $z[n] = I[n] + jQ[n]$ is DC-centered, multiplied by a coherent-power-normalized **Hann window** (`length = 128`), zero-padded to **`N_fft = 512`**, centered with `fftshift`, and peak-normalized in decibels ($20\log_{10}(|Z[k]| / \max |Z|)$).

![Frequency-Domain Magnitude Spectra](../artifacts/eda/figures/05_frequency_domain_fft.png)
*Figure 5: Hann-windowed, zero-padded ($N_{\text{fft}}=512$) normalized magnitude spectra across 9 representative modulations and 4 SNRs.*

![Complete 11-Class Signal Gallery at +18 dB](../artifacts/eda/figures/06_all_11_classes_at_18db.png)
*Figure 6: Complete 11-class gallery at $+18\text{ dB}$ comparing time waveforms, I/Q constellations, and FFT spectra side-by-side.*

### 2.3 Physical Interpretation (Task 2 Questions)

1. **Why does a constellation become more dispersed at low SNR?**  
   Additive white Gaussian noise adds independent zero-mean Gaussian perturbations $(n_I, n_Q) \sim \mathcal{N}(0, \sigma^2)$ to every symbol. At $-10\text{ dB}$, noise power is $10\times$ signal power, overwhelming inter-symbol spacing and spreading discrete points into an isotropic circular Gaussian cloud.
2. **Which modulation types appear easiest or hardest to distinguish visually?**  
   At $+10$ to $+18\text{ dB}$, constant-envelope FSK (`CPFSK`, `GFSK` clean circular rings with `PAPR < 1 dB`) and linear 1D trajectories (`BPSK`, `PAM4`) are easiest to recognize. Hardest pairs are **`QAM16` vs. `QAM64`** (dense overlapping square grids over only 128 samples with arbitrary carrier phase/frequency offset and root-raised-cosine pulse shaping) and **`WBFM` vs. `AM-DSB`** (during silent pauses in the source speech audio, both collapse to near-constant carriers).
3. **Can two modulation types have similar-looking constellations at low SNR?**  
   Yes. At $\le -10\text{ dB}$, virtually all 11 modulations converge to nearly identical circular Gaussian clouds (excess kurtosis $\approx +0.1$, spectral flatness $\approx 0.54\text{--}0.56$).
4. **What information can be observed in the time and frequency domains?**  
   Time-domain $I/Q$ waveforms reveal envelope variations (`QAM`/`PAM` vs. constant-envelope `FSK`), symbol transition rates, and $90^\circ$ quadrature phase relationships. FFT magnitude spectra reveal occupied bandwidth, carrier spikes, and noise-floor height—**but cannot distinguish modulations sharing identical pulse-shaping bandwidths** (`BPSK`, `QPSK`, `8PSK`, `QAM16`, `QAM64`, `PAM4` all exhibit nearly identical passband spectra in Figure 5), proving why CNNs must process raw $I/Q$ time series.

---

## 3. Leakage-Free Preprocessing & Reference `VT-CNN2` Baseline (Task 3)

### 3.1 Label Encoding, Reproducibility & Normalization Strategy

- **Input Representation:** Each frame is formatted as `(1, 2, 128)` (`float32`), equivalent to Keras channels-last `(2, 128, 1)`.
- **Label Encoding (`LabelMap`):** Deterministic alphabetical mapping `0..10`: `8PSK=0`, `AM-DSB=1`, `AM-SSB=2`, `BPSK=3`, `CPFSK=4`, `GFSK=5`, `PAM4=6`, `QAM16=7`, `QAM64=8`, `QPSK=9`, `WBFM=10`.
- **Reproducibility:** Fixed `seed = 42` across Python `random`, NumPy, and PyTorch/cuDNN deterministic execution; configs, normalizer parameters, and label mappings are persisted as JSON.
- **Zero-Leakage Normalization Ablation (Validation Set Only):** Because EDA showed raw `std ≈ 0.006`, we compared four normalization strategies on the validation split while leaving `test.npz` completely untouched (`channel_zscore` statistics were fit strictly on `train.npz`):

| Strategy | Epochs Run | Best Epoch | Best Val Loss | Best Val Acc (%) | Best Val Macro-F1 | Train Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| `raw` | 72 | 62 | 1.2514 | 51.05% | 0.5153 | 847.3 |
| `l2_frame` | 69 | 59 | 1.1901 | 55.00% | 0.5551 | 1078.5 |
| `rms_frame` *(selected)* | 52 | 42 | 1.1857 | 55.15% | 0.5654 | 631.2 |
| `channel_zscore` | 44 | 34 | 1.1939 | 54.73% | 0.5445 | 654.6 |

![Preprocessing Normalization Comparison on Validation Split](../artifacts/baseline/figures/02_normalization_comparison_val.png)
*Figure 7: Validation accuracy vs. SNR across four normalization strategies. Scaling `0.006`-scale inputs to unit scale (`rms_frame`, `l2_frame`, `channel_zscore`) yields +3.7% to +4.1% overall gain and ~8–10% gain at high SNR compared to `raw`.*

### 3.2 Reference `VT-CNN2` Architecture & Training Protocol

We implemented the detailed Table 1 `VT-CNN2` architecture in PyTorch (`Conv2D(256, 1×3)` $\to$ `Conv2D(80, 2×3)` $\to$ `Flatten(10560)` $\to$ `Dense(256)` $\to$ `Dense(11)`, `Dropout = 0.6`, Glorot uniform on Conv2D/output Dense, He normal on `Dense(256)`, `ZeroPadding2D(0, 2)`, Adam `lr = 1e-3`, `batch_size = 1024`, early stopping `patience = 10`). *(Note: We follow the detailed Table 1 specification with `ZeroPadding2D(0,2)`, `Dropout = 0.6`, and `Dense(256)`, rather than the condensed `128`-unit / `0.5`-dropout slide summary.)*

| Layer | Details | Output Shape (Keras Equiv.) | Output Shape (PyTorch NCHW) | Parameters | MACs / Sample |
|---|---|---|---|---:|---:|
| `Input` | Normalized I/Q frame | `(2, 128, 1)` | `(1, 1, 2, 128)` | 0 | 0 |
| `ZeroPadding2D_1` | Padding (0, 2) | `(2, 132, 1)` | `(1, 1, 2, 132)` | 0 | 0 |
| `Conv2D_1` | 256 filters, kernel (1x3), valid, ReLU, Glorot uniform | `(2, 130, 256)` | `(1, 256, 2, 130)` | 1,024 | 199,680 |
| `Dropout_1` | Rate: 0.6 | `(2, 130, 256)` | `(1, 256, 2, 130)` | 0 | 0 |
| `ZeroPadding2D_2` | Padding (0, 2) | `(2, 134, 256)` | `(1, 256, 2, 134)` | 0 | 0 |
| `Conv2D_2` | 80 filters, kernel (2x3), valid, ReLU, Glorot uniform | `(1, 132, 80)` | `(1, 80, 1, 132)` | 122,960 | 16,220,160 |
| `Dropout_2` | Rate: 0.6 | `(1, 132, 80)` | `(1, 80, 1, 132)` | 0 | 0 |
| `Flatten` | - | `(10560,)` | `(1, 10560)` | 0 | 0 |
| `Dense_1 (FC)` | 256 units, ReLU, He normal | `(256,)` | `(1, 256)` | 2,703,616 | 2,703,360 |
| `Dropout_3` | Rate: 0.6 | `(256,)` | `(1, 256)` | 0 | 0 |
| `Dense_2 (Output)` | 11 units, Logits (Softmax at eval), Glorot uniform | `(11,)` | `(1, 11)` | 2,827 | 2,816 |

![VT-CNN2 Training and Validation Curves](../artifacts/baseline/figures/01_training_curves.png)
*Figure 8: Training and validation cross-entropy loss and accuracy for the selected `rms_frame` `VT-CNN2` model (`epochs_run = 52`, early-stopping best checkpoint restored from epoch `42`).*

---

## 4. Untouched Test Evaluation & Computational Cost (Task 3 Results)

### 4.1 Aggregate & Per-SNR Test Metrics

- **Untouched Test Split (`33,000` frames):** **Accuracy = `54.99%`** | **Macro-F1 = `0.5641`** | **Weighted-F1 = `0.5641`** | **Macro-Precision = `0.6656`** | **Macro-Recall = `0.5499`** | **Loss = `1.1844`**

| SNR (dB) | Support | Accuracy (%) | Macro-F1 | Macro-Precision | Macro-Recall |
|---:|---:|---:|---:|---:|---:|
| -20 | 1650 | 9.64% | 0.0278 | 0.1178 | 0.0964 |
| -18 | 1650 | 9.39% | 0.0278 | 0.1764 | 0.0939 |
| -16 | 1650 | 9.39% | 0.0271 | 0.1364 | 0.0939 |
| -14 | 1650 | 10.97% | 0.0524 | 0.2035 | 0.1097 |
| -12 | 1650 | 13.27% | 0.0884 | 0.2115 | 0.1327 |
| -10 | 1650 | 19.82% | 0.1687 | 0.2721 | 0.1982 |
| -8 | 1650 | 32.48% | 0.2994 | 0.3693 | 0.3248 |
| -6 | 1650 | 49.64% | 0.4770 | 0.5011 | 0.4964 |
| -4 | 1650 | 60.85% | 0.5951 | 0.6217 | 0.6085 |
| -2 | 1650 | 70.18% | 0.6850 | 0.6965 | 0.7018 |
| +0 | 1650 | 77.45% | 0.7615 | 0.7682 | 0.7745 |
| +2 | 1650 | 80.12% | 0.7818 | 0.8081 | 0.8012 |
| +4 | 1650 | 81.70% | 0.7947 | 0.8255 | 0.8170 |
| +6 | 1650 | 81.76% | 0.7923 | 0.8227 | 0.8176 |
| +8 | 1650 | 82.00% | 0.7964 | 0.8349 | 0.8200 |
| +10 | 1650 | 83.03% | 0.8075 | 0.8327 | 0.8303 |
| +12 | 1650 | 82.06% | 0.7960 | 0.8282 | 0.8206 |
| +14 | 1650 | 82.00% | 0.7950 | 0.8324 | 0.8200 |
| +16 | 1650 | 81.88% | 0.7933 | 0.8300 | 0.8188 |
| +18 | 1650 | 82.18% | 0.7976 | 0.8332 | 0.8218 |

![VT-CNN2 Baseline Test Accuracy and Macro-F1 vs SNR](../artifacts/baseline/figures/03_accuracy_and_f1_vs_snr.png)
*Figure 9: Overall test accuracy and Macro-F1 across all 20 SNR levels on `RML2016.10a`.*

### 4.2 Per-Class Metrics & Confusion Matrices

| Modulation | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| `8PSK` | 0.6202 | 0.5193 | 0.5653 | 3000 |
| `AM-DSB` | 0.5739 | 0.5750 | 0.5744 | 3000 |
| `AM-SSB` | 0.2569 | 0.9640 | 0.4056 | 3000 |
| `BPSK` | 0.8930 | 0.5813 | 0.7042 | 3000 |
| `CPFSK` | 0.8992 | 0.6037 | 0.7224 | 3000 |
| `GFSK` | 0.8572 | 0.6163 | 0.7171 | 3000 |
| `PAM4` | 0.9355 | 0.6667 | 0.7785 | 3000 |
| `QAM16` | 0.3785 | 0.1257 | 0.1887 | 3000 |
| `QAM64` | 0.5080 | 0.6317 | 0.5632 | 3000 |
| `QPSK` | 0.7791 | 0.4727 | 0.5884 | 3000 |
| `WBFM` | 0.6205 | 0.2927 | 0.3977 | 3000 |

![Per-Modulation Test Accuracy vs SNR](../artifacts/baseline/figures/04_per_class_accuracy_vs_snr.png)
*Figure 10: Per-modulation test accuracy heatmap and SNR curves.*

![Normalized Confusion Matrices at -10, 0, +10, +18 dB](../artifacts/baseline/figures/05_confusion_matrices_selected_snrs.png)
*Figure 11: Row-normalized confusion matrices (%) at critical SNR thresholds (`-10 dB`, `0 dB`, `+10 dB`, `+18 dB`).*

![Overall Test Confusion Matrix Across All 20 SNRs](../artifacts/baseline/figures/06_confusion_matrix_overall.png)
*Figure 12: Overall row-normalized test confusion matrix aggregated across all 20 SNR levels.*

### 4.3 Computational Cost Assessment

| Metric | Measured Value |
|---|---|
| **Total / Trainable Parameters** | `2,830,427` (`95.5%` in `Flatten -> Dense_1`) |
| **Saved Checkpoint Size** | `10.801 MiB` (`artifacts/baseline/vtcnn2_best.pt`) |
| **Compute Complexity / Sample** | `19,126,016` MACs (`~38,252,032` FLOPs) |
| **Training Wall Time (CUDA, `rms_frame`)** | `631.2 s` (`52` epochs, `12.14 s/epoch`) |
| **Inference Latency (`cpu`, batch=1024)** | `169.828 ms/batch` (`165.85 us/sample`, `6,029.6 samples/s`) |
| **Inference Latency (`cuda`, batch=1024)** | `23.653 ms/batch` (`23.10 us/sample`, `43,293.4 samples/s`) |

---

## 5. Critical Discussion, Limitations & Roadmap to Tasks 4–5

1. **Low-SNR Collapse onto `AM-SSB` (`≤ -10 dB`):** Below `-10 dB`, accuracy drops from `19.82%` toward random chance (`9.64%` at `-20 dB`), with `87–95%` of frames predicted as `AM-SSB` (giving `AM-SSB` `0.9640` recall but `0.2569` precision). As verified in EDA Figure 2, `AM-SSB` in `RML2016.10a` exhibits broadband noise-like spectral flatness (`0.565`), so the classifier defaults to `AM-SSB` whenever AWGN masks deterministic symbol structure.
2. **`QAM16` vs. `QAM64` Confusion at High SNR:** Even at `+10` and `+18 dB`, `83–87%` of `QAM16` frames are misclassified as `QAM64` (`QAM16` overall recall `0.1257`, F1 `0.1887`). Two shallow `(1×3)` and `(2×3)` convolutions lack the temporal receptive field needed to accumulate constellation density statistics over 128 samples under random phase/frequency offsets.
3. **`WBFM` vs. `AM-DSB` Speech-Silence Ambiguity:** At `+10` and `+18 dB`, `55–59%` of `WBFM` frames are predicted as `AM-DSB` because both analog classes were synthesized from spoken audio containing silent intervals where the modulated waveform reduces near an unmodulated carrier.
4. **Architectural Bottleneck for Task 4:** `Flatten(10560) -> Dense(256)` holds `2,703,616` of `2,830,427` weights (`95.5%`). Replacing heavy flattening with **global pooling + sequential/residual/self-attention layers** (`CNN-LSTM`/`CLDNN`, `ResNet-1D`, or `Transformer`) in Task 4 is expected to capture longer-range symbol transitions, reduce parameter count, and better separate `QAM16` from `QAM64`—which we will verify via accuracy-vs-SNR curves and `t-SNE` latent embeddings.

---

## 6. Reproducibility & References

### Reproducing All Results

```bash
pip install -r requirements-eda-baseline.txt
python -m deep_learning_for_signal_modulation --output-dir data/splits --seed 42
python scripts/run_eda.py
python scripts/run_baseline.py
python scripts/generate_report.py
pytest -v tests/test_pipeline.py
```

### References

- **Dataset Source:** DeepSig RadioML `RML2016.10a`, available via https://www.deepsig.ai/datasets.
- [1] J. O'Shea, J. Corgan, and T. C. Clancy, "Convolutional Radio Modulation Recognition Networks," *Engineering Applications of Neural Networks (EANN)*, Springer CCIS, vol. 629, pp. 213–226, 2016.
- [2] T. J. O'Shea, T. Roy, and T. C. Clancy, "Over-the-Air Deep Learning Based Radio Signal Classification," *IEEE Journal of Selected Topics in Signal Processing*, vol. 12, no. 1, pp. 168–179, Feb. 2018.
- [3] S. Wu et al., "A transformer-based framework with complex-valued convolution and enhanced Bi-LSTM for automatic modulation recognition," *Physical Communication*, vol. 73, art. 102824, 2025.
- [4] S. Islam et al., "Designing novel deep learning based frameworks for performance improvement of automatic modulation classification," *Engineering Applications of Artificial Intelligence*, vol. 152, art. 110796, 2025.
- [5] M. H. Rahman et al., "Joint deep learning–empowered efficient automatic modulation recognition for fifth-generation-and-beyond wireless systems," *Engineering Applications of Artificial Intelligence*, vol. 177, part 1, art. 114851, 2026.
- [6] H. Zeng, W. Quan, Z. Chen, Z. Wu, and R. Peng, "TCA-Net: A Multi-Frequency Interactive Learning Network for Automatic Modulation Recognition," *Signal Processing*, vol. 226, p. 109670, 2025.