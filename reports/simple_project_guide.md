# Automatic Modulation Classification (AMC) — Simple Project Guide

**Course:** Wireless Communication Networks and Systems (ENSIA, 4th Year, Semester 1, 2026–2027)  
**Scope:** Simple overview of the project, the `RML2016.10a` dataset, Exploratory Data Analysis (EDA), Preprocessing, and the `VT-CNN2` Baseline Model (Tasks 1–3).

---

## 1. What Is This Project? (The Big Picture)

When devices communicate wirelessly (5G, 6G, Wi-Fi, satellites), they encode data onto radio waves using different **modulation schemes**—essentially different rules for changing a wave's **amplitude** (height), **phase** (timing shift), or **frequency** (speed of oscillation).

Normally, a receiver knows ahead of time which modulation the transmitter is using. **Automatic Modulation Classification (AMC)** removes that requirement: the receiver listens directly to a raw, noisy radio signal and uses a **deep learning model** to identify the modulation type on its own. This is a core building block of **Intelligent Radio** and **Software-Defined Radio (SDR)**, allowing systems to monitor crowded spectrum, detect interference, and adapt dynamically in real time.

---

## 2. What Is Our Goal?

The central project question is:
> *How can deep learning automatically identify the modulation scheme of a received wireless signal, and how does its performance change with the Signal-to-Noise Ratio (SNR)?*

As the teaching team emphasizes, this is **not a competition for the highest accuracy**—what matters most is **scientific rigor, zero data leakage, reproducibility, and signal-processing interpretation**:

1. **Tasks 1–3 (Week 10 Milestone — completed):**
   - Load and audit the `RML2016.10a` dataset.
   - Visualize signals in time, I/Q constellation, and frequency (FFT) domains to understand physically *why* noise hurts classification.
   - Build a clean, leakage-free `70% / 15% / 15%` preprocessing pipeline and train the reference **`VT-CNN2`** baseline (`54.99%` test accuracy overall; `82–83%` at high SNR).
2. **Tasks 4–5 (Week 15 Final Defense — next phase):**
   - Build and tune stronger architectures (e.g., `CNN-LSTM`/`CLDNN`, `ResNet-1D`, `Transformer`, or 2D spectrogram/constellation CNNs).
   - Compare them against `VT-CNN2` using accuracy-vs-SNR curves, confusion matrices, complexity trade-offs, and `t-SNE` feature plots, then write the final IEEE-style report.

---

## 3. What Is the Data? (`RML2016.10a` Explained Simply)

Imagine taking **220,000 short snapshots** of radio waves (each snapshot is just **128 time steps** long).

### What a Single Snapshot Looks Like
Every snapshot is a **`2 × 128` matrix** of floating-point numbers:
- **Row 0 (`I` — In-phase)** and **Row 1 (`Q` — Quadrature):** Together, `I` and `Q` represent the radio wave in **complex baseband** ($z[n] = I[n] + jQ[n]$). Think of $(I, Q)$ as `(x, y)` coordinates of a spinning wave:
  - Distance from `(0, 0)` = **amplitude** (signal strength).
  - Angle around `(0, 0)` = **phase** (wave timing).
  - You need **both** `I` and `Q` because many modulations differ only in phase or symmetry, which disappears if you look at just amplitude or a frequency spectrum alone.

### What We Are Trying to Predict (11 Modulation Classes)
- **Phase-based digital (PSK):** `BPSK` (2 phases), `QPSK` (4 phases), `8PSK` (8 phases)
- **Amplitude + Phase digital (QAM):** `QAM16` (16 points), `QAM64` (64 points)
- **Amplitude-based digital (PAM):** `PAM4` (4 levels)
- **Frequency-based digital (FSK):** `CPFSK`, `GFSK`
- **Analog (voice/audio signals):** `AM-DSB`, `AM-SSB`, `WBFM`

### Why There Are 20 SNR Levels (`-20 dB` to `+18 dB`)
**SNR (Signal-to-Noise Ratio)** measures how strong the signal is compared to background static (noise):
- **`-20 dB` (very noisy):** Noise is 100× stronger than the signal—signals look like random static (accuracy drops near random guessing, ~`9.1%`).
- **`0 dB`:** Signal and noise have equal power.
- **`+18 dB` (clean):** Very clear signal where constellations and waveforms are sharp (accuracy reaches ~`82–83%` on `VT-CNN2`).

### Dataset Size & Clean Split
- **Total:** `11 classes × 20 SNRs × 1,000 snapshots = 220,000` examples (`611.229 MiB` in `RML2016.10a_dict.pkl`).
- **Stratified Split** (same class and SNR balance in every subset, zero overlap):
  - **Train:** `154,000` (`70%`)
  - **Validation:** `33,000` (`15%`)
  - **Test:** `33,000` (`15%`, kept untouched until final evaluation)

---

## 4. What Was Done & What Each EDA Block Means

Think of the EDA (`src/deep_learning_for_signal_modulation/eda.py`) as a **health check + X-ray** of the radio signals before feeding them into a neural network:

1. **Block 1 — Data Health Check (`inspect_raw_pickle`):**
   - *What it does:* Checks file size (`611.229 MiB`), lists all `11` modulation names and `20` noise levels, and scans for broken (`NaN`/infinite) numbers or duplicate copies (`0` found).
   - *Why we did it:* Confirms the dataset isn't corrupted, has no duplicate signals that could leak across splits, and verifies exact label names (e.g., `QAM16` instead of `16QAM`).

2. **Block 2 — Balance & Split Check (`artifacts/eda/figures/01_dataset_and_split_balance.png`):**
   - *What it does:* Draws a grid showing that every modulation and every noise level has the exact same number of examples (`1,000` each), split cleanly into `700 train / 150 val / 150 test` with zero overlap.
   - *Why we did it:* Proves the dataset is completely balanced and our train/val/test split is fair and leakage-free.

3. **Block 3 — Signal Numbers & Energy Check (`artifacts/eda/figures/02_signal_statistics_vs_snr.png`):**
   - *What it does:* Measures basic statistics of the training signals (amplitude scale, PAPR, excess kurtosis, and spectral flatness vs. SNR).
   - *Why we did it:* Revealed a huge clue—the raw numbers were tiny (`std ≈ 0.006` instead of `~1.0`), which weakens neural network training. Fixing that scale with `rms_frame` normalization boosted validation accuracy from **51.05% to 55.15%**.

4. **Block 4 — Wave Shapes Over Time (`artifacts/eda/figures/03_time_domain_iq.png`):**
   - *What it does:* Plots `I` and `Q` over time from noisy (`-10 dB`) to clean (`+18 dB`).
   - *Why we did it:* Shows how static buries the wave at low SNR, and showed why `WBFM` and `AM-DSB` sometimes look like flat lines even when clean (their original audio recordings had silent pauses between words).

5. **Block 5 — 2D Shape / Constellation Plots (`artifacts/eda/figures/04_constellation_diagrams.png`):**
   - *What it does:* Plots `Q` against `I` like `(x, y)` dots to show the geometric signature of each modulation.
   - *Why we did it:* Explains visually why models struggle:
     - At low SNR (`-10 dB`), noise turns every modulation into the same round cloud of dots.
     - Even when clean (`+18 dB`), `QAM16` and `QAM64` look crowded and similar over a short 128-step snapshot, and `WBFM` and `AM-DSB` look alike during silent pauses.

6. **Block 6 — Frequency / Pitch Plots (`artifacts/eda/figures/05_frequency_domain_fft.png`):**
   - *What it does:* Uses FFT (`N_fft = 512`, Hann window) to show which frequencies each signal uses.
   - *Why we did it:* Proves that **frequency alone isn't enough**: signals like `BPSK`, `QPSK`, `8PSK`, `QAM16`, and `QAM64` occupy almost the exact same frequency band, so a model *needs* the full `I` and `Q` time-domain data to tell them apart.

7. **Block 7 — All 11 Classes Cheat-Sheet (`artifacts/eda/figures/06_all_11_classes_at_18db.png`):**
   - *What it does:* Puts all 11 modulations side-by-side (Time + Constellation + Frequency) at clean `+18 dB`.
   - *Why we did it:* Gives the team one complete visual reference sheet for reports and presentation slides.

---

## 5. Data Preprocessing (`src/deep_learning_for_signal_modulation/preprocessing.py`)

1. **Splitting Safely First (`70% / 15% / 15%`):**
   - Stratified across every `(modulation, SNR)` pair (`700 / 150 / 150`), with `audit_splits` confirming `0` overlapping sample IDs and keeping `test.npz` untouched until final evaluation.
2. **Turning Class Names into Numbers (`LabelMap`):**
   - Converts the 11 modulation names (sorted alphabetically) into integers `0..10` and saves the mapping in `artifacts/baseline/label_mapping.json`.
3. **Fixing the Signal Scale (`IQNormalizer`):**
   - Tested 4 strategies **on the validation set only** (fitting any dataset-level stats strictly on train):
     - `raw` (no scaling): **51.05%** val accuracy
     - `channel_zscore` (train-only mean/std per channel): **54.73%** val accuracy
     - `l2_frame` (unit L2 energy per frame): **55.00%** val accuracy
     - **`rms_frame` (Winner — unit RMS power per frame):** **55.15%** val accuracy
   - `rms_frame` brings tiny `0.006` values up to ~`1.0` (+4.1% accuracy boost and faster convergence), preserves `I/Q` phase and shape, and works frame-by-frame with zero cross-sample leakage.
4. **Tensor Formatting & Reproducibility:**
   - Reshapes `(2, 128)` into `(batch, 1, 2, 128)` for `Conv2d`, fixes random seeds (`set_seed(42)`), and saves `normalizer.json`, `label_mapping.json`, and `config.json`.

---

## 6. Baseline Model (`VT-CNN2`), Training & Results

### Architecture (`src/deep_learning_for_signal_modulation/model.py`, Table 1)
1. **Input:** `(1, 2, 128)` normalized `I/Q` frame.
2. **Conv2D Layer 1:** `256` filters of size `1 × 3` (with `ZeroPad2D(0, 2)`), `ReLU`, `Dropout(0.6)` — extracts short 3-sample patterns on `I` and `Q` separately.
3. **Conv2D Layer 2:** `80` filters of size `2 × 3` (with `ZeroPad2D(0, 2)`), `ReLU`, `Dropout(0.6)` — spans both `I` and `Q` together to capture amplitude/phase relationships. No pooling is used so fine phase timing is preserved.
4. **Classifier Head:** `Flatten(10,560) -> Dense(256, ReLU) -> Dropout(0.6) -> Dense(11)`.
5. **Size:** `2,830,427` trainable parameters (`10.801 MiB` checkpoint; `95.5%` sit in the `10,560 -> 256` Dense layer).

### Training Setup (`src/deep_learning_for_signal_modulation/baseline.py`)
- **Optimizer & Loss:** `Adam` (`lr = 1e-3`), `CrossEntropyLoss`, batch size `1024`, fixed seed `42`.
- **Early Stopping (`patience = 10`):** Monitored validation loss up to `100` max epochs; the winning `rms_frame` model stopped at **epoch 52** (`631.2s` on GPU) and restored **epoch 42** (`val_loss = 1.1857`, `val_acc = 55.15%`).

### Untouched Test Set Results
- **Overall Test Performance:** **`54.99%` Accuracy** | **`0.5641` Macro-F1** | **`0.6656` Macro-Precision** | **`0.5499` Macro-Recall**
- **Performance by SNR:**
  - Heavy noise (`-20` to `-14 dB`): `9.64%–10.97%` (near random guessing `9.09%`; noisy frames mostly map to broadband `AM-SSB`).
  - Transition (`-10` to `0 dB`): climbs from `19.82%` (`-10 dB`) $\to$ `49.64%` (`-6 dB`) $\to$ `77.45%` (`0 dB`).
  - Clean signals (`+2` to `+18 dB`): plateaus at **`80%–83%`** (`83.03%` at `+10 dB`, `82.18%` at `+18 dB`).
- **Main Remaining Confusions:** `QAM16` vs. `QAM64` (short 128-sample window and shallow 3-tap filters) and `WBFM` vs. `AM-DSB` (silent speech pauses).
- **Speed:** `23.653 ms` per `1024`-sample batch on CUDA (`~43,293 samples/s`) and `169.828 ms` on CPU (`~6,030 samples/s`).
