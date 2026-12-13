<h1 align="center">HUATNet<br>Temporal–Context State Organization for Uncertainty-Aware Aero-Engine RUL Prediction</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB" alt="Python 3.10 or later">
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C" alt="PyTorch 2.0 or later">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-238636" alt="MIT license"></a>
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#framework-architecture">Framework</a> ·
  <a href="#representative-highlights">Highlights</a> ·
  <a href="#repository-structure">Code</a> ·
  <a href="#quick-start">Quick Start</a>
</p>

## Overview

Operating conditions and observation disturbances can change how aero-engine sensor readings reflect degradation. HUATNet combines temporal degradation information with contextual operating responses to estimate remaining useful life (RUL) and characterize predictive uncertainty.

- **Temporal and contextual encoding** extracts degradation features and organizes multiscale local responses into context evidence.
- **Uncertainty-guided interaction** regulates how contextual evidence contributes to temporal representations, which support degradation, context, and uncertainty state organization.
- **Probabilistic lifetime estimation** produces an RUL estimate with predictive uncertainty. Local evolution regularization guides lifetime learning.

The study evaluates prediction accuracy, uncertainty characterization, and noise robustness on **C-MAPSS** and **N-CMAPSS**.

## Framework Architecture

<p align="center">
  <img src="assets/figure-01-framework.png" width="760" alt="HUATNet architecture from the manuscript, showing joint encoding, posterior-guided interaction, state organization, probabilistic prediction, and the training objective.">
</p>

<p align="center"><em>Figure 1. Overall architecture and training workflow of HUATNet.</em></p>

## Representative Highlights

### Probabilistic RUL trajectories

<p align="center">
  <img src="assets/figure-15-rul-trajectories.png" width="820" alt="True RUL, predicted means, and 95 percent prediction intervals for FD004 and DS06 under clean and 10 dB conditions.">
</p>

<p align="center"><em>Figure 15. Probabilistic RUL trajectories on FD004 and DS06 under clean and 10 dB conditions.</em></p>

### Noise robustness

<p align="center">
  <img src="assets/figure-16-noise-robustness.png" width="820" alt="RMSE across clean, 30 dB, 20 dB, and 10 dB inputs for FD002, FD004, DS02, and DS06.">
</p>

<p align="center"><em>Figure 16. Noise robustness comparison on FD002, FD004, DS02, and DS06.</em></p>

## Repository Structure

```text
HUATNet/
├── assets/                      # Figures 1, 15, and 16 from the manuscript
├── configs/
│   └── cmapss.json               # Window and sensor settings for C-MAPSS
├── huatnet_tools/
│   ├── framework.py             # Temporal and context branch interfaces
│   ├── temporal.py              # Temporal self-attention with token penalties
│   ├── posterior.py             # Shared Gaussian posterior and reparameterization
│   ├── interaction.py           # Posterior-conditioned attention and contextual injection
│   ├── states.py                # Degradation, context, and uncertainty state organization
│   ├── losses.py                # Regression, dynamics, KL, and joint loss functions
│   ├── prepare.py               # C-MAPSS normalization and sliding windows
│   ├── evaluate.py              # Metrics computed from prediction CSV files
│   └── plot.py                  # Trajectory, parity, and uncertainty plots
├── requirements.txt
└── LICENSE
```

## Quick Start

### Environment setup

Use Python 3.10 or later.

```bash
git clone https://github.com/Peng410/HUATNet.git
cd HUATNet
pip install -r requirements.txt
```

### Using the framework components

`TemporalTokenAttention` updates temporal features with learned key penalties.
`SharedPosterior` maps temporal, context evidence, and operating-condition
summaries to Gaussian parameters. Use `sample_posterior` to draw a latent state
and pass the same draw to `PosteriorCrossAttention` and `StateOrganization`.
The interaction returns attention weights and the injected context, which the
state readout uses alongside the fused temporal sequence.

### C-MAPSS data preparation

Place the official C-MAPSS text files in a local directory.

```text
datasets/CMAPSSData/
  train_FD004.txt
  test_FD004.txt
  RUL_FD004.txt
```

```bash
python -m huatnet_tools.prepare --raw-dir datasets/CMAPSSData --subset FD004 --output data/FD004
```

The default configuration selects 14 sensors and constructs windows of 50 observations. Sensor values are normalized within operating groups defined by the first operating setting rounded to one decimal place. All scaling statistics are fitted on the official training partition. The three operating settings use a separate training-fitted scaler.

Training windows advance by one observation. Short histories repeat the first observation on the left, with a corresponding valid-observation mask. Each test engine contributes its final observed window. RUL labels are capped at 125 cycles. Preprocessing statistics are saved in a JSON file alongside the window arrays.

| Array | Shape | Meaning |
| --- | --- | --- |
| `x` | `(samples, 50, 14)` | Normalized sensor observations |
| `operating_settings` | `(samples, 50, 3)` | Normalized operating settings |
| `rul` | `(samples,)` | RUL labels in cycles |
| `engine_id` | `(samples,)` | Engine identifiers within the source partition |
| `cycle` | `(samples,)` | Window endpoints |
| `valid_mask` | `(samples, 50)` | Observed positions marked as true |

### Prediction evaluation

Provide predictions in a CSV file. The same evaluation interface accepts C-MAPSS and N-CMAPSS predictions expressed in cycles.

| Column | Use |
| --- | --- |
| `y_true`, `y_pred` | Required reference and predicted RUL |
| `lower`, `upper` | Optional prediction interval bounds, supplied together |
| `predictive_sd` | Optional predictive standard deviation |
| `engine_id`, `cycle` | Optional identifiers for trajectory visualization |

```bash
python -m huatnet_tools.evaluate --csv results/predictions.csv --output results/metrics.json
```

RMSE and MAE are reported in cycles. NASA Score is the sum of asymmetric penalties, using denominators 13 for underestimation and 10 for overestimation. PICP measures interval coverage, while MPIW measures interval width in cycles. Pearson correlation compares predictive standard deviation with absolute RUL error. Constant inputs produce a JSON `null` correlation.

### Visualization

```bash
python -m huatnet_tools.plot --csv results/lifecycle.csv --kind trajectory --engine 135 --output figures/trajectory.pdf
python -m huatnet_tools.plot --csv results/predictions.csv --kind parity --output figures/parity.pdf
python -m huatnet_tools.plot --csv results/predictions.csv --kind uncertainty-error --output figures/uncertainty_error.pdf
```

Trajectory plots display the supplied observations, predictions, and interval bounds in cycle order. Plotting supports PDF, SVG, and 300-dpi PNG output.

## License

The repository utilities are distributed under the MIT License.
