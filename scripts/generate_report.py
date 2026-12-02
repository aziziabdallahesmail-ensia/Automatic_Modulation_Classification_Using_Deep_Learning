"""Generate grounded Markdown technical reports with embedded EDA & baseline diagrams."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _load_artifacts(eda_dir: Path, baseline_dir: Path) -> dict:
    return {
        "eda_summary": json.loads((eda_dir / "eda_summary.json").read_text(encoding="utf-8")),
        "baseline": json.loads((baseline_dir / "baseline_results.json").read_text(encoding="utf-8")),
        "snr_stats": pd.read_csv(eda_dir / "train_stats_by_snr.csv"),
        "mod_stats": pd.read_csv(eda_dir / "train_stats_by_modulation.csv"),
        "test_snr": pd.read_csv(baseline_dir / "test_metrics_by_snr.csv"),
        "label_map": json.loads((baseline_dir / "label_mapping.json").read_text(encoding="utf-8")),
    }


def generate_intermediate_report(
    eda_dir: Path = ROOT / "artifacts" / "eda",
    baseline_dir: Path = ROOT / "artifacts" / "baseline",
    out_path: Path = ROOT / "reports" / "intermediate_assessment_report.md",
) -> Path:
    """Create the Week 10 Intermediate Assessment Markdown report with embedded figures."""
    data = _load_artifacts(eda_dir, baseline_dir)
    eda_summary = data["eda_summary"]
    baseline = data["baseline"]
    snr_stats = data["snr_stats"]
    mod_stats = data["mod_stats"]
    test_snr = data["test_snr"]
    label_map = data["label_map"]

    raw = eda_summary["raw_pickle_metadata"]
    split_audit = eda_summary["split_audit"]
    iq_stats = eda_summary["train_global_iq_stats"]
    sel = baseline["selected_model"]
    train_sum = sel["training_summary"]
    te = baseline["test_evaluation"]
    cost = te["computational_cost"]

    lines: list[str] = []
    lines.append("# Week 10 Intermediate Progress Report: Automatic Modulation Classification Using Deep Learning on RML2016.10a\n")
    lines.append("**Institution:** The National School of Artificial Intelligence (ENSIA) — Intelligent Systems Engineering Department (4th Year, Semester 1, 2026–2027)  ")
    lines.append("**Course:** Wireless Communication Networks and Systems  ")
    lines.append("**Teaching Team:** Dr. Amir Djouama (Coordinator), Dr. Sahraoui Yacine, Dr. Hakim Tayakout, Dr. Nadira Benmedakhene  ")
    lines.append("**Scope:** Tasks 1–3 — Dataset Verification & EDA, Signal Visualization & Physical Interpretation, Leakage-Free Preprocessing, and Reference `VT-CNN2` Baseline\n")
    lines.append("---\n")

    lines.append("## Executive Summary\n")
    lines.append(
        "This report documents the experimental foundation completed for the Week 10 Intermediate Assessment of the Automatic Modulation Classification (AMC) project. "
        "We verified the DeepSig **RadioML `RML2016.10a`** benchmark (`220,000` complex baseband frames of shape `2 × 128` across `11` modulations and `20` SNRs from `-20 dB` to `+18 dB`), "
        "audited data integrity (`0` non-finite entries, `0` duplicate frames), and built a deterministic, jointly stratified **70% / 15% / 15%** (`154,000 / 33,000 / 33,000`) split with zero sample-ID overlap.\n\n"
        "Quantitative Exploratory Data Analysis (EDA) uncovered a critical numerical characteristic: raw `I/Q` frames exhibit very small amplitudes (`std_I = 0.005811`, `std_Q = 0.006246`, mean frame L2 norm $= 0.09664$). "
        "Guided by this finding, we evaluated four normalization strategies strictly on the **validation split** (`raw`, `l2_frame`, `rms_frame`, `channel_zscore` fitted on train only). "
        "Per-frame RMS normalization (`rms_frame`) improved validation accuracy from `51.05%` (`raw`) to **`55.15%`** while cutting convergence from `72` to `52` epochs. "
        "Evaluated once on the untouched test split (`33,000` frames), the reference `VT-CNN2` model (`2,830,427` parameters) achieved **`54.99%` overall accuracy**, **`0.5641` Macro-F1**, and **`83.03%` accuracy at `+10 dB`** (`82.18%` at `+18 dB`).\n"
    )

    lines.append("### End-to-End Experimental Pipeline\n")
    lines.append("```mermaid")
    lines.append("flowchart LR")
    lines.append('    A["Raw Pickle<br/>RML2016.10a_dict.pkl<br/>(220,000 x 2 x 128)"] --> B["Stratified 70/15/15 Split<br/>by (Modulation, SNR)<br/>Zero Overlap Audit"]')
    lines.append('    B --> C["Train (70%): 154,000<br/>EDA + Fit LabelMap &<br/>IQNormalizer"]')
    lines.append('    B --> D["Validation (15%): 33,000<br/>Normalization Ablation &<br/>Early Stopping (p=10)"]')
    lines.append('    B --> E["Test (15%): 33,000<br/>Untouched Until<br/>Single Final Eval"]')
    lines.append('    C --> F["VT-CNN2 Baseline<br/>2,830,427 Params<br/>(rms_frame)"]')
    lines.append('    D --> F')
    lines.append('    F --> E')
    lines.append('    E --> G["Metrics & Diagnostics<br/>54.99% Acc | 0.5641 F1<br/>SNR Curves & CMs"]')
    lines.append("```\n")

    lines.append("---\n")
    lines.append("## 1. Dataset Setup, Verification & Structure (Task 1)\n")
    lines.append("### 1.1 File Verification & Dataset Specifications\n")
    lines.append("Following Section 3.1 of the project specification, the downloaded dataset was verified directly from disk (`RML2016.10a_dict.pkl` acquired via KaggleHub mirror of DeepSig RadioML 2016.10a [1]):\n")
    lines.append("| Property | Verified Value |")
    lines.append("|---|---|")
    lines.append(f"| **File Name & Format** | `{raw['file_name']}` — {raw['format']} |")
    lines.append(f"| **Exact File Size** | `{raw['size_bytes']:,}` bytes (`{raw['size_mib']:.3f} MiB`) |")
    lines.append(f"| **Total Observations** | `{raw['total_observations']:,}` frames across `{raw['num_blocks']}` `(modulation, SNR)` blocks |")
    lines.append(f"| **Frames per Block** | `1,000` frames per `(modulation, SNR)` pair (uniformly balanced) |")
    lines.append(f"| **Frame Shape & Dtype** | `{raw['observation_shapes'][0]}` (`2 × 128`: row 0 = `I`, row 1 = `Q`), `{raw['source_dtypes'][0]}` |")
    lines.append(f"| **Modulation Classes ({raw['num_classes']})** | {', '.join(f'`{m}`' for m in raw['modulation_classes'])} |")
    lines.append(f"| **SNR Range ({raw['num_snr_levels']} levels)** | `{raw['snr_levels_db'][0]} dB` to `{raw['snr_levels_db'][-1]:+d} dB` in `2 dB` increments |")
    lines.append(f"| **Integrity Checks** | `{raw['nonfinite_values']}` NaN/Inf values; `{raw['exact_duplicate_groups']}` exact duplicate frame groups |\n")

    lines.append("### 1.2 Class Balance & Stratified 70 / 15 / 15 Split Audit\n")
    lines.append("| Split | Frames | Fraction | Strata Covered | Frames / Stratum | Overlap With Other Splits | Finite |")
    lines.append("|---|---:|---:|---:|---:|---:|---|")
    for split_name in ("train", "validation", "test"):
        sp = split_audit["splits"][split_name]
        lines.append(
            f"| `{split_name}` | {sp['count']:,} | {sp['fraction']*100:.1f}% | "
            f"{sp['num_strata']} | {sp['stratum_min_count']}–{sp['stratum_max_count']} | 0 | Yes |"
        )
    lines.append("")
    lines.append("![Dataset Class-by-SNR Distribution and Stratified Split Balance](../artifacts/eda/figures/01_dataset_and_split_balance.png)")
    lines.append("*Figure 1: Uniform 1,000-frame-per-stratum distribution across all 11 modulations × 20 SNRs (left) and verified 70/15/15 stratified train/validation/test partition (right).*\n")

    lines.append("### 1.3 Physical & Signal-Processing Foundations (Task 1 Questions)\n")
    lines.append(
        "1. **What information is represented by the $I$ and $Q$ components?**  \n"
        "   A modulated passband RF waveform $s(t) = A(t)\\cos(2\\pi f_c t + \\phi(t))$ is down-converted at the receiver into complex baseband $z[n] = I[n] + jQ[n] = A[n]e^{j\\phi[n]}$. "
        "$I[n]$ (in-phase) captures the cosine projection and $Q[n]$ (quadrature) captures the orthogonal $-\\sin$ projection. Together they encode instantaneous envelope amplitude $A[n] = \\sqrt{I[n]^2 + Q[n]^2}$ and instantaneous phase $\\phi[n] = \\operatorname{atan2}(Q[n], I[n])$.\n"
        "2. **Why are complex baseband samples useful for modulation recognition?**  \n"
        "   Digital and analog modulations encode information in phase (`BPSK`, `QPSK`, `8PSK`), amplitude (`PAM4`, `AM-DSB`), joint amplitude-phase constellations (`QAM16`, `QAM64`), or instantaneous frequency $d\\phi/dt$ (`CPFSK`, `GFSK`, `WBFM`). "
        "Complex $I/Q$ samples preserve relative phase polarity and positive/negative spectral asymmetry (critical for distinguishing `AM-SSB` from `AM-DSB` or higher-order PSK/QAM).\n"
        "3. **What does the SNR represent?**  \n"
        "   The Signal-to-Noise Ratio $\\text{SNR}_{\\text{dB}} = 10\\log_{10}(P_{\\text{signal}} / P_{\\text{noise}})$ measures the ratio of desired signal power to additive channel noise power. At $-20\\text{ dB}$, noise power is $100\\times$ signal power; at $0\\text{ dB}$, they are equal; at $+18\\text{ dB}$, signal power exceeds noise by $\\approx 63\\times$.\n"
        "4. **Why does the dataset contain observations at different SNR values?**  \n"
        "   Real wireless receivers operate across widely varying link budgets, fading, and interference conditions. Evaluating from $-20\\text{ dB}$ to $+18\\text{ dB}$ reveals each classifier's waterfall curve, noise-floor breakdown threshold, and high-SNR ceiling.\n"
    )

    lines.append("---\n")
    lines.append("## 2. Signal Visualization & Exploratory Analysis (Task 2)\n")
    lines.append("### 2.1 Quantitative Signal-Processing Statistics (Training Split Only)\n")
    lines.append(
        f"Computing statistics strictly on `train.npz` (`154,000` frames) prevents any test-set peeking. "
        f"Globally, raw `I` and `Q` values have `mean_I = {iq_stats['mean_i']:.6f}`, `mean_Q = {iq_stats['mean_q']:.6f}`, "
        f"`std_I = {iq_stats['std_i']:.6f}`, `std_Q = {iq_stats['std_q']:.6f}`, and frame L2 norm $= {iq_stats['frame_l2_norm_mean']:.5f} \\pm {iq_stats['frame_l2_norm_std']:.5f}$ (`min = {iq_stats['frame_l2_norm_min']:.5f}`, `max = {iq_stats['frame_l2_norm_max']:.5f}`).\n"
    )
    lines.append("| SNR (dB) | Mean L2 Norm | Std(I) | Std(Q) | Mean PAPR (dB) | Excess Kurtosis (I) | Norm. $|C_{40}|$ | Spectral Flatness |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for snr in (-20, -14, -10, -6, -2, 0, 4, 10, 14, 18):
        row = snr_stats.loc[snr_stats["snr_db"] == snr].iloc[0]
        lines.append(
            f"| {int(snr):+d} | {row['l2_norm_mean']:.5f} | {row['std_i_mean']:.5f} | {row['std_q_mean']:.5f} | "
            f"{row['papr_db_mean']:.2f} | {row['kurtosis_i_mean']:.3f} | {row['abs_c40_norm_mean']:.3f} | {row['spectral_flatness_mean']:.3f} |"
        )
    lines.append("")
    lines.append("| Modulation | Family | Mean L2 Norm | Mean PAPR (dB) | Excess Kurtosis (I) | Norm. $|C_{40}|$ | Spectral Flatness |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for _, r in mod_stats.iterrows():
        lines.append(
            f"| `{r['modulation']}` | {r['family']} | {r['l2_norm_mean']:.5f} | {r['papr_db_mean']:.2f} | "
            f"{r['kurtosis_i_mean']:.3f} | {r['abs_c40_norm_mean']:.3f} | {r['spectral_flatness_mean']:.3f} |"
        )
    lines.append("")
    lines.append("![Signal Processing Statistics Across SNR Levels](../artifacts/eda/figures/02_signal_statistics_vs_snr.png)")
    lines.append("*Figure 2: Frame L2 energy norm, PAPR, in-phase excess kurtosis, and spectral flatness vs. SNR across all 11 modulations in the training split.*\n")

    lines.append("### 2.2 Time-Domain, Constellation & Frequency-Domain Visualizations\n")
    lines.append(
        "We selected 9 representative modulations covering **PSK** (`BPSK`, `QPSK`, `8PSK`), **QAM** (`QAM16`, `QAM64`), **PAM** (`PAM4`), **FSK** (`GFSK`), **Analog AM** (`AM-DSB`), and **Analog FM** (`WBFM`) "
        "across `SNR ∈ {-10, 0, +10, +18} dB`, plus a complete 11-class gallery at `+18 dB` (median-energy representative frames):\n"
    )
    lines.append("![Time-Domain Baseband I and Q Waveforms](../artifacts/eda/figures/03_time_domain_iq.png)")
    lines.append("*Figure 3: Overlaid time-domain $I[n]$ (blue) and $Q[n]$ (orange) waveforms across 9 representative modulations and 4 SNR levels.*\n")
    lines.append("![I/Q Constellation Diagrams](../artifacts/eda/figures/04_constellation_diagrams.png)")
    lines.append("*Figure 4: $Q$ vs. $I$ constellation plots (8 frames per cell in teal + highlighted median frame in dark slate) across 9 modulations and 4 SNRs.*\n")
    lines.append(
        "**FFT Settings (Figure 5):** Each 128-sample complex frame $z[n] = I[n] + jQ[n]$ is DC-centered, multiplied by a coherent-power-normalized **Hann window** (`length = 128`), "
        "zero-padded to **`N_fft = 512`**, centered with `fftshift`, and peak-normalized in decibels ($20\\log_{10}(|Z[k]| / \\max |Z|)$).\n"
    )
    lines.append("![Frequency-Domain Magnitude Spectra](../artifacts/eda/figures/05_frequency_domain_fft.png)")
    lines.append("*Figure 5: Hann-windowed, zero-padded ($N_{\\text{fft}}=512$) normalized magnitude spectra across 9 representative modulations and 4 SNRs.*\n")
    lines.append("![Complete 11-Class Signal Gallery at +18 dB](../artifacts/eda/figures/06_all_11_classes_at_18db.png)")
    lines.append("*Figure 6: Complete 11-class gallery at $+18\\text{ dB}$ comparing time waveforms, I/Q constellations, and FFT spectra side-by-side.*\n")

    lines.append("### 2.3 Physical Interpretation (Task 2 Questions)\n")
    lines.append(
        "1. **Why does a constellation become more dispersed at low SNR?**  \n"
        "   Additive white Gaussian noise adds independent zero-mean Gaussian perturbations $(n_I, n_Q) \\sim \\mathcal{N}(0, \\sigma^2)$ to every symbol. At $-10\\text{ dB}$, noise power is $10\\times$ signal power, overwhelming inter-symbol spacing and spreading discrete points into an isotropic circular Gaussian cloud.\n"
        "2. **Which modulation types appear easiest or hardest to distinguish visually?**  \n"
        "   At $+10$ to $+18\\text{ dB}$, constant-envelope FSK (`CPFSK`, `GFSK` clean circular rings with `PAPR < 1 dB`) and linear 1D trajectories (`BPSK`, `PAM4`) are easiest to recognize. "
        "Hardest pairs are **`QAM16` vs. `QAM64`** (dense overlapping square grids over only 128 samples with arbitrary carrier phase/frequency offset and root-raised-cosine pulse shaping) and **`WBFM` vs. `AM-DSB`** (during silent pauses in the source speech audio, both collapse to near-constant carriers).\n"
        "3. **Can two modulation types have similar-looking constellations at low SNR?**  \n"
        "   Yes. At $\\le -10\\text{ dB}$, virtually all 11 modulations converge to nearly identical circular Gaussian clouds (excess kurtosis $\\approx +0.1$, spectral flatness $\\approx 0.54\\text{--}0.56$).\n"
        "4. **What information can be observed in the time and frequency domains?**  \n"
        "   Time-domain $I/Q$ waveforms reveal envelope variations (`QAM`/`PAM` vs. constant-envelope `FSK`), symbol transition rates, and $90^\\circ$ quadrature phase relationships. "
        "FFT magnitude spectra reveal occupied bandwidth, carrier spikes, and noise-floor height—**but cannot distinguish modulations sharing identical pulse-shaping bandwidths** (`BPSK`, `QPSK`, `8PSK`, `QAM16`, `QAM64`, `PAM4` all exhibit nearly identical passband spectra in Figure 5), proving why CNNs must process raw $I/Q$ time series.\n"
    )

    lines.append("---\n")
    lines.append("## 3. Leakage-Free Preprocessing & Reference `VT-CNN2` Baseline (Task 3)\n")
    lines.append("### 3.1 Label Encoding, Reproducibility & Normalization Strategy\n")
    lines.append(
        "- **Input Representation:** Each frame is formatted as `(1, 2, 128)` (`float32`), equivalent to Keras channels-last `(2, 128, 1)`.\n"
        "- **Label Encoding (`LabelMap`):** Deterministic alphabetical mapping `0..10`: "
        + ", ".join(f"`{k}={v}`" for k, v in label_map["class_to_idx"].items())
        + ".\n"
        "- **Reproducibility:** Fixed `seed = 42` across Python `random`, NumPy, and PyTorch/cuDNN deterministic execution; configs, normalizer parameters, and label mappings are persisted as JSON.\n"
        "- **Zero-Leakage Normalization Ablation (Validation Set Only):** Because EDA showed raw `std ≈ 0.006`, we compared four normalization strategies on the validation split while leaving `test.npz` completely untouched (`channel_zscore` statistics were fit strictly on `train.npz`):\n"
    )
    lines.append("| Strategy | Epochs Run | Best Epoch | Best Val Loss | Best Val Acc (%) | Best Val Macro-F1 | Train Time (s) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for r in baseline["normalization_ablation_val"]:
        marker = " *(selected)*" if r["normalization"] == sel["normalization"] else ""
        lines.append(
            f"| `{r['normalization']}`{marker} | {r['epochs_run']} | {r['best_epoch']} | {r['best_val_loss']:.4f} | "
            f"{r['best_val_acc']*100:.2f}% | {r['best_val_macro_f1']:.4f} | {r['total_train_time_s']:.1f} |"
        )
    lines.append("")
    lines.append("![Preprocessing Normalization Comparison on Validation Split](../artifacts/baseline/figures/02_normalization_comparison_val.png)")
    lines.append("*Figure 7: Validation accuracy vs. SNR across four normalization strategies. Scaling `0.006`-scale inputs to unit scale (`rms_frame`, `l2_frame`, `channel_zscore`) yields +3.7% to +4.1% overall gain and ~8–10% gain at high SNR compared to `raw`.*\n")

    lines.append("### 3.2 Reference `VT-CNN2` Architecture & Training Protocol\n")
    lines.append(
        "We implemented the detailed Table 1 `VT-CNN2` architecture in PyTorch (`Conv2D(256, 1×3)` $\\to$ `Conv2D(80, 2×3)` $\\to$ `Flatten(10560)` $\\to$ `Dense(256)` $\\to$ `Dense(11)`, "
        "`Dropout = 0.6`, Glorot uniform on Conv2D/output Dense, He normal on `Dense(256)`, `ZeroPadding2D(0, 2)`, Adam `lr = 1e-3`, `batch_size = 1024`, early stopping `patience = 10`). "
        "*(Note: We follow the detailed Table 1 specification with `ZeroPadding2D(0,2)`, `Dropout = 0.6`, and `Dense(256)`, rather than the condensed `128`-unit / `0.5`-dropout slide summary.)*\n"
    )
    lines.append("| Layer | Details | Output Shape (Keras Equiv.) | Output Shape (PyTorch NCHW) | Parameters | MACs / Sample |")
    lines.append("|---|---|---|---|---:|---:|")
    for layer in cost["architecture_layers"]:
        lines.append(
            f"| `{layer['layer']}` | {layer['details']} | `{tuple(layer['output_shape_keras_equiv'])}` | "
            f"`{tuple(layer['output_shape_nchw'])}` | {layer['params']:,} | {layer['macs']:,} |"
        )
    lines.append("")
    lines.append("![VT-CNN2 Training and Validation Curves](../artifacts/baseline/figures/01_training_curves.png)")
    lines.append(f"*Figure 8: Training and validation cross-entropy loss and accuracy for the selected `{sel['normalization']}` `VT-CNN2` model (`epochs_run = {train_sum['epochs_run']}`, early-stopping best checkpoint restored from epoch `{train_sum['best_epoch']}`).*\n")

    lines.append("---\n")
    lines.append("## 4. Untouched Test Evaluation & Computational Cost (Task 3 Results)\n")
    lines.append("### 4.1 Aggregate & Per-SNR Test Metrics\n")
    lines.append(
        f"- **Untouched Test Split (`{te['num_samples']:,}` frames):** **Accuracy = `{te['accuracy']*100:.2f}%`** | **Macro-F1 = `{te['macro_f1']:.4f}`** | "
        f"**Weighted-F1 = `{te['weighted_f1']:.4f}`** | **Macro-Precision = `{te['macro_precision']:.4f}`** | **Macro-Recall = `{te['macro_recall']:.4f}`** | **Loss = `{te['loss']:.4f}`**\n"
    )
    lines.append("| SNR (dB) | Support | Accuracy (%) | Macro-F1 | Macro-Precision | Macro-Recall |")
    lines.append("|---:|---:|---:|---:|---:|---:|")
    for _, row in test_snr.iterrows():
        lines.append(
            f"| {int(row['snr_db']):+d} | {int(row['support'])} | {row['accuracy']*100:.2f}% | "
            f"{row['macro_f1']:.4f} | {row['macro_precision']:.4f} | {row['macro_recall']:.4f} |"
        )
    lines.append("")
    lines.append("![VT-CNN2 Baseline Test Accuracy and Macro-F1 vs SNR](../artifacts/baseline/figures/03_accuracy_and_f1_vs_snr.png)")
    lines.append("*Figure 9: Overall test accuracy and Macro-F1 across all 20 SNR levels on `RML2016.10a`.*\n")

    lines.append("### 4.2 Per-Class Metrics & Confusion Matrices\n")
    lines.append("| Modulation | Precision | Recall | F1-Score | Support |")
    lines.append("|---|---:|---:|---:|---:|")
    cls_rep = te["classification_report"]
    for mod in raw["modulation_classes"]:
        m = cls_rep[mod]
        lines.append(
            f"| `{mod}` | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1-score']:.4f} | {int(m['support'])} |"
        )
    lines.append("")
    lines.append("![Per-Modulation Test Accuracy vs SNR](../artifacts/baseline/figures/04_per_class_accuracy_vs_snr.png)")
    lines.append("*Figure 10: Per-modulation test accuracy heatmap and SNR curves.*\n")
    lines.append("![Normalized Confusion Matrices at -10, 0, +10, +18 dB](../artifacts/baseline/figures/05_confusion_matrices_selected_snrs.png)")
    lines.append("*Figure 11: Row-normalized confusion matrices (%) at critical SNR thresholds (`-10 dB`, `0 dB`, `+10 dB`, `+18 dB`).*\n")
    lines.append("![Overall Test Confusion Matrix Across All 20 SNRs](../artifacts/baseline/figures/06_confusion_matrix_overall.png)")
    lines.append("*Figure 12: Overall row-normalized test confusion matrix aggregated across all 20 SNR levels.*\n")

    lines.append("### 4.3 Computational Cost Assessment\n")
    lines.append("| Metric | Measured Value |")
    lines.append("|---|---|")
    lines.append(f"| **Total / Trainable Parameters** | `{cost['parameters']['total']:,}` (`95.5%` in `Flatten -> Dense_1`) |")
    lines.append(f"| **Saved Checkpoint Size** | `{sel['checkpoint_size_mib']:.3f} MiB` (`artifacts/baseline/vtcnn2_best.pt`) |")
    lines.append(f"| **Compute Complexity / Sample** | `{cost['macs_per_sample']:,}` MACs (`~{cost['approx_flops_per_sample']:,}` FLOPs) |")
    lines.append(f"| **Training Wall Time (CUDA, `rms_frame`)** | `{train_sum['total_train_time_s']:.1f} s` (`{train_sum['epochs_run']}` epochs, `{train_sum['mean_epoch_time_s']:.2f} s/epoch`) |")
    for bench in cost["inference_latency"]:
        lines.append(
            f"| **Inference Latency (`{bench['device']}`, batch={bench['batch_size']})** | "
            f"`{bench['ms_per_batch']:.3f} ms/batch` (`{bench['us_per_sample']:.2f} us/sample`, `{bench['throughput_samples_per_sec']:,.1f} samples/s`) |"
        )
    lines.append("")

    lines.append("---\n")
    lines.append("## 5. Critical Discussion, Limitations & Roadmap to Tasks 4–5\n")
    lines.append(
        "1. **Low-SNR Collapse onto `AM-SSB` (`≤ -10 dB`):** Below `-10 dB`, accuracy drops from `19.82%` toward random chance (`9.64%` at `-20 dB`), with `87–95%` of frames predicted as `AM-SSB` (giving `AM-SSB` `0.9640` recall but `0.2569` precision). "
        "As verified in EDA Figure 2, `AM-SSB` in `RML2016.10a` exhibits broadband noise-like spectral flatness (`0.565`), so the classifier defaults to `AM-SSB` whenever AWGN masks deterministic symbol structure.\n"
        "2. **`QAM16` vs. `QAM64` Confusion at High SNR:** Even at `+10` and `+18 dB`, `83–87%` of `QAM16` frames are misclassified as `QAM64` (`QAM16` overall recall `0.1257`, F1 `0.1887`). "
        "Two shallow `(1×3)` and `(2×3)` convolutions lack the temporal receptive field needed to accumulate constellation density statistics over 128 samples under random phase/frequency offsets.\n"
        "3. **`WBFM` vs. `AM-DSB` Speech-Silence Ambiguity:** At `+10` and `+18 dB`, `55–59%` of `WBFM` frames are predicted as `AM-DSB` because both analog classes were synthesized from spoken audio containing silent intervals where the modulated waveform reduces near an unmodulated carrier.\n"
        "4. **Architectural Bottleneck for Task 4:** `Flatten(10560) -> Dense(256)` holds `2,703,616` of `2,830,427` weights (`95.5%`). Replacing heavy flattening with **global pooling + sequential/residual/self-attention layers** (`CNN-LSTM`/`CLDNN`, `ResNet-1D`, or `Transformer`) in Task 4 is expected to capture longer-range symbol transitions, reduce parameter count, and better separate `QAM16` from `QAM64`—which we will verify via accuracy-vs-SNR curves and `t-SNE` latent embeddings.\n"
    )

    lines.append("---\n")
    lines.append("## 6. Reproducibility & References\n")
    lines.append("### Reproducing All Results\n")
    lines.append("```bash")
    lines.append("pip install -r requirements-eda-baseline.txt")
    lines.append("python -m deep_learning_for_signal_modulation --output-dir data/splits --seed 42")
    lines.append("python scripts/run_eda.py")
    lines.append("python scripts/run_baseline.py")
    lines.append("python scripts/generate_report.py")
    lines.append("pytest -v tests/test_pipeline.py")
    lines.append("```\n")
    lines.append("### References\n")
    lines.append("- **Dataset Source:** DeepSig RadioML `RML2016.10a`, available via https://www.deepsig.ai/datasets.")
    lines.append("- [1] J. O'Shea, J. Corgan, and T. C. Clancy, \"Convolutional Radio Modulation Recognition Networks,\" *Engineering Applications of Neural Networks (EANN)*, Springer CCIS, vol. 629, pp. 213–226, 2016.")
    lines.append("- [2] T. J. O'Shea, T. Roy, and T. C. Clancy, \"Over-the-Air Deep Learning Based Radio Signal Classification,\" *IEEE Journal of Selected Topics in Signal Processing*, vol. 12, no. 1, pp. 168–179, Feb. 2018.")
    lines.append("- [3] S. Wu et al., \"A transformer-based framework with complex-valued convolution and enhanced Bi-LSTM for automatic modulation recognition,\" *Physical Communication*, vol. 73, art. 102824, 2025.")
    lines.append("- [4] S. Islam et al., \"Designing novel deep learning based frameworks for performance improvement of automatic modulation classification,\" *Engineering Applications of Artificial Intelligence*, vol. 152, art. 110796, 2025.")
    lines.append("- [5] M. H. Rahman et al., \"Joint deep learning–empowered efficient automatic modulation recognition for fifth-generation-and-beyond wireless systems,\" *Engineering Applications of Artificial Intelligence*, vol. 177, part 1, art. 114851, 2026.")
    lines.append("- [6] H. Zeng, W. Quan, Z. Chen, Z. Wu, and R. Peng, \"TCA-Net: A Multi-Frequency Interactive Learning Network for Automatic Modulation Recognition,\" *Signal Processing*, vol. 226, p. 109670, 2025.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def generate_report(
    eda_dir: Path = ROOT / "artifacts" / "eda",
    baseline_dir: Path = ROOT / "artifacts" / "baseline",
    out_path: Path = ROOT / "reports" / "eda_and_baseline_report.md",
) -> Path:
    """Generate both the concise summary report and the full Week 10 intermediate report."""
    # Keep the detailed intermediate report updated as well
    generate_intermediate_report(eda_dir=eda_dir, baseline_dir=baseline_dir)

    data = _load_artifacts(eda_dir, baseline_dir)
    eda_summary = data["eda_summary"]
    baseline = data["baseline"]
    snr_stats = data["snr_stats"]
    mod_stats = data["mod_stats"]
    test_snr = data["test_snr"]

    raw = eda_summary["raw_pickle_metadata"]
    split_audit = eda_summary["split_audit"]
    iq_stats = eda_summary["train_global_iq_stats"]
    sel = baseline["selected_model"]
    te = baseline["test_evaluation"]
    cost = te["computational_cost"]

    lines: list[str] = []
    lines.append("# Automatic Modulation Classification (AMC) — EDA, Preprocessing & VT-CNN2 Baseline Report\n")
    lines.append("**Module:** Wireless Communication Networks and Systems (ENSIA, 4th Year, Semester 1, 2026–2027)  ")
    lines.append("**Tasks Covered:** Task 1 (Dataset Exploration), Task 2 (Signal Visualization & Physical Analysis), Task 3 (Leakage-Free Preprocessing & VT-CNN2 Baseline)\n")

    lines.append("## 1. Dataset Verification & Structure (Task 1)\n")
    lines.append(f"- **Source File:** `{raw['file_name']}` ({raw['format']})")
    lines.append(f"- **Exact File Size:** {raw['size_bytes']:,} bytes ({raw['size_mib']:.3f} MiB)")
    lines.append(f"- **Total Observations:** {raw['total_observations']:,} complex I/Q frames across {raw['num_blocks']} `(modulation, SNR)` blocks")
    lines.append(f"- **Sample Shape & Dtype:** `{raw['observation_shapes'][0]}` (`2 × 128`, I row 0, Q row 1), dtype `{raw['source_dtypes'][0]}`")
    lines.append(f"- **Modulation Classes ({raw['num_classes']}):** {', '.join(f'`{m}`' for m in raw['modulation_classes'])}")
    lines.append(f"- **SNR Levels ({raw['num_snr_levels']}):** `{raw['snr_levels_db'][0]} dB` to `{raw['snr_levels_db'][-1]:+d} dB` in `2 dB` steps (1,000 frames per class per SNR — perfectly balanced)")
    lines.append(f"- **Data Quality Audit:** `{raw['nonfinite_values']}` NaN/Inf values; `{raw['exact_duplicate_groups']}` exact duplicate frame groups\n")

    lines.append("### 1.1 Stratified Split Integrity (70 / 15 / 15)\n")
    lines.append("| Split | Frames | Fraction | Strata Covered | Frames / Stratum | Overlap With Other Splits |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for split_name in ("train", "validation", "test"):
        sp = split_audit["splits"][split_name]
        lines.append(
            f"| `{split_name}` | {sp['count']:,} | {sp['fraction']*100:.1f}% | "
            f"{sp['num_strata']} | {sp['stratum_min_count']}–{sp['stratum_max_count']} | 0 |"
        )
    lines.append("")

    lines.append("## 2. Exploratory Signal Statistics & Visualizations (Task 2)\n")
    lines.append(
        f"Training-split raw I/Q amplitude statistics reveal a key numerical property: "
        f"`mean_I = {iq_stats['mean_i']:.6f}`, `mean_Q = {iq_stats['mean_q']:.6f}`, "
        f"`std_I = {iq_stats['std_i']:.6f}`, `std_Q = {iq_stats['std_q']:.6f}`, and "
        f"mean frame L2 norm $= {iq_stats['frame_l2_norm_mean']:.5f}$ (`min = {iq_stats['frame_l2_norm_min']:.5f}`, `max = {iq_stats['frame_l2_norm_max']:.5f}`).\n"
    )
    for fig in eda_summary["generated_figures"]:
        lines.append(f"![{fig}](../artifacts/eda/figures/{fig})\n")

    lines.append("## 3. Preprocessing Ablation & VT-CNN2 Baseline (Task 3)\n")
    lines.append("| Strategy | Epochs Run | Best Epoch | Best Val Loss | Best Val Acc (%) | Best Val Macro-F1 | Train Time (s) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for r in baseline["normalization_ablation_val"]:
        lines.append(
            f"| `{r['normalization']}` | {r['epochs_run']} | {r['best_epoch']} | {r['best_val_loss']:.4f} | "
            f"{r['best_val_acc']*100:.2f}% | {r['best_val_macro_f1']:.4f} | {r['total_train_time_s']:.1f} |"
        )
    lines.append("")
    lines.append(
        f"- **Selected Normalization:** `{sel['normalization']}` | **Test Accuracy:** {te['accuracy']*100:.2f}% | "
        f"**Macro-F1:** {te['macro_f1']:.4f} | **Parameters:** {cost['parameters']['total']:,}\n"
    )
    for fig in baseline["generated_figures"]:
        lines.append(f"![{fig}](../artifacts/baseline/figures/{fig})\n")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


if __name__ == "__main__":
    p = generate_report()
    print(f"Wrote reports: {p} and {ROOT / 'reports' / 'intermediate_assessment_report.md'}")
