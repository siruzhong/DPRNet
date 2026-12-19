# Perceive, Route, Modulate: Dynamic Pattern Recalibration for Time Series Forecasting

<p align="center">
  <a href="https://iclr.cc/"><img src="https://img.shields.io/badge/ICLR-2027-blue.svg" alt="ICLR 2027"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-green.svg" alt="Apache-2.0 License"></a>
  <img src="https://img.shields.io/badge/Python-3.9%2B-blue.svg" alt="Python 3.9+">
  <img src="https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg" alt="PyTorch">
</p>

Official PyTorch implementation of **Dynamic Pattern Recalibration (DPR)** and the minimalist forecaster **DPRNet** from our ICLR 2027 paper:

> **Perceive, Route, Modulate: Dynamic Pattern Recalibration for Time Series Forecasting**  
> Siru Zhong, Zhao Meng, Haohuan Fu, Haoyang Li, Qingsong Wen, Yuxuan Liang

<p align="center">
  <img src="assets/dpr_framework.png" alt="DPR Framework Overview" width="95%">
</p>

## Highlights

- **Token-level feature recalibration (`Perceive → Route → Modulate`):** Standard forecasting backbones apply globally shared feature mappings across all temporal tokens. DPR perceives local multi-scale context via depthwise 1D convolutions (or pointwise projection for patch tokens), routes each token continuously over $K$ learned prototypes via scaled cosine softmax, and applies residual Hadamard modulation $\tilde{\mathbf{h}} = \mathbf{h} \odot (\mathbf{1} + \gamma \mathbf{m})$ over an orthogonally regularized response basis.
- **Universal plug-in gains across diverse backbones:** Evaluated across 7 mainstream architectures (Informer, Crossformer, TimesNet, PatchTST, TimeMixer, TimeFilter, WPMixer) over 11 benchmarks spanning energy, finance, climate, healthcare, epidemiology, cloud ops, and solar physics, DPR consistently improves forecasting accuracy with minimal parameter overhead and no sparse dispatch or load-balancing penalty.
- **Minimalist standalone architecture (DPRNet):** A Transformer-free patch-MLP with DPR (~0.60M parameters, 0.028 GMAC/sample on ETTh1) achieving strong accuracy across volatile and regular benchmarks at lower latency than leading Transformer, mixing, and sparse-MoE baselines.

---

## Standalone Usage (Drop-in PyTorch Module)

Plug **DPR** directly into any PyTorch sequence model operating on `[B, L, d]` hidden states:

```python
import sys
sys.path.insert(0, "src")

import torch
from basicts.modules.dpr import TemporalContextualGating, dpr_orthogonal_loss

# Use use_multiscale=True (k=3,7) for sequential tokens, or conv_kernels=(1,) for patch tokens
dpr = TemporalContextualGating(
    d_model=256,
    num_patterns=8,
    use_multiscale=True,
    identity_init=True,  # near-identity start (gamma=0.1)
)

hidden = torch.randn(32, 96, 256)              # [B, L, d]
recalibrated, aux = dpr(hidden, return_aux=True)
routing_probs = aux["routing_probs"]           # [B, L, K]

# Training-only orthogonal regularization on the response basis (removed at inference)
orth_loss = 1e-4 * dpr_orthogonal_loss(dpr.mode_table)
```

For BasicTS backbones, configure DPR via [`DPRConfig`](src/basicts/configs/dpr_config.py) (`enabled=True`, `adapter_type="dpr"`, `num_patterns=8`, `orth_lambda=1e-4`).

---

## Installation

1. Install PyTorch matching your CUDA/CPU stack (see [pytorch.org](https://pytorch.org/get-started/locally/)).
2. Clone the repository and install Python dependencies:

```bash
git clone https://github.com/siruzhong/DPRNet.git
cd DPRNet
pip install -r requirements.txt
```

All scripts under `experiments/` and `scripts/` automatically add `src/` to `sys.path`, so `pip install -e .` is not required.

---

## Datasets

The main evaluation uses **11 public benchmarks**: `ETTh1`, `ETTh2`, `ETTm1`, `ETTm2`, `Weather`, `Illness`, `ExchangeRate`, `COVID19`, `VIX`, `NABCPU`, and `Sunspots`.

Datasets are not bundled in the repository. Place the raw files under `datasets/raw_data/<name>/`, then build the BasicTS `.npy` splits under `datasets/<name>/`:

```bash
# Prepare all 11 core benchmarks
bash scripts/data_preparation/run.sh

# Or prepare a single dataset
python scripts/data_preparation/ETTh1/generate_training_data.py
```

| Dataset(s) | Raw file(s) under `datasets/raw_data/<name>/` | Public source |
| --- | --- | --- |
| `ETTh1`, `ETTh2`, `ETTm1`, `ETTm2` | `<name>.csv` | [ETDataset](https://github.com/zhouhaoyi/ETDataset) |
| `Weather`, `ExchangeRate`, `Illness` | `<name>.csv` | [Autoformer / Time-Series-Library](https://github.com/thuml/Time-Series-Library) |
| `COVID19` | `time_series_covid19_confirmed_global.csv` | [JHU CSSE COVID-19](https://github.com/CSSEGISandData/COVID-19) |
| `VIX` | `VIXCLS.csv` | [FRED VIXCLS](https://fred.stlouisfed.org/series/VIXCLS) |
| `NABCPU` | `ec2_cpu_utilization_*.csv` | [Numenta Anomaly Benchmark (NAB)](https://github.com/numenta/NAB) |
| `Sunspots` | `SN_m_tot_V2.0.csv` | [WDC-SILSO v2.0](https://www.sidc.be/SILSO/datafiles) |

Exact column layouts and split ratios (6:2:2 for ETT; 7:1:2 for all others) are documented at the top of each script in [`scripts/data_preparation/`](scripts/data_preparation/).

---

## Reproducing Paper Experiments

All drivers auto-detect visible GPUs via `torch.cuda.device_count()` (restrict devices with `CUDA_VISIBLE_DEVICES=0,1` or `--gpus 0 1`) and support `--help` for filtering models, datasets, horizons, and seeds.

| Paper Section / Table / Figure | Description | Command |
| --- | --- | --- |
| **RQ1** — Table 1 | Core plug-in transfer (7 hosts × 11 benchmarks, Raw vs. +DPR) | `python experiments/run_plugin.py` (or `--mode grid`) |
| **RQ2** — Table 2 | Matched conditional-modulation controls (Global/Local SE, FiLM, Gated Residual, DPR) | `python experiments/run_controls.py --suite matched` |
| **RQ2** — Table 4 | 3-seed routing controls (Raw, Static mixture, Gated FFN, DPR) | `python experiments/run_controls.py --suite routing` |
| **RQ3** — Table 3 | Standalone **DPRNet** on the 8 main-table benchmarks | `python experiments/run_dprnet.py` |
| **RQ4** — Figure 4 | Static capacity scaling (`2xW`, `2xD`, `2xB`, `param_match`) vs. DPR | `python experiments/run_scaling.py` |
| **RQ4** — Table 6 | Component ablation study (`wo_multiscale`, `wo_orth`, `wo_identity`, `discrete_top2`) | `python experiments/run_ablation.py` |
| **RQ4** — Table 7 | DPRNet vs. w/o DPR vs. Sparse MoE Top-$k$ | `python experiments/run_moe_vs_dpr.py` |
| **Section 4.5** — Figure 5 | Qualitative forecast & routing visualization | `python scripts/visualize_routing.py --checkpoint <path> --dataset ExchangeRate` |

---

## Repository Structure

```text
DPRNet/
├── assets/
│   └── dpr_framework.png             # Paper framework diagram
├── src/basicts/
│   ├── modules/dpr.py                # TemporalContextualGating (DPR), controls & orth loss
│   ├── configs/dpr_config.py         # DPRConfig dataclass
│   ├── models/
│   │   ├── DPRNet/                   # Minimalist standalone forecaster
│   │   ├── MoEDPRNet/                # Sparse Top-k MoE comparison baseline
│   │   ├── Informer/ Crossformer/ PatchTST/ TimesNet/ TimeMixer/ TimeFilter/ WPMixer/
│   │   └── iTransformer/             # Standalone baseline reference
│   └── runners/                      # BasicTS runner, taskflows & callbacks
├── experiments/
│   ├── run_plugin.py                 # RQ1: Cross-backbone plug-in transfer
│   ├── run_controls.py               # RQ2: Matched modulation & routing controls
│   ├── run_dprnet.py                 # RQ3: Standalone DPRNet (Table 3)
│   ├── run_scaling.py                # RQ4: Static capacity scaling vs. DPR
│   ├── run_ablation.py               # RQ4: Component ablations
│   └── run_moe_vs_dpr.py             # RQ4: DPR vs. Sparse MoE Top-k
├── scripts/
│   ├── visualize_routing.py          # Figure 5: Qualitative routing visualization
│   └── data_preparation/             # Data preparation scripts for all 11 core benchmarks
├── requirements.txt
├── LICENSE                           # Apache License 2.0
└── NOTICE                            # Third-party attributions
```

---

## Citation

If you find this repository or paper helpful in your research, please consider citing:

```bibtex
@inproceedings{zhong2027dpr,
  title     = {Perceive, Route, Modulate: Dynamic Pattern Recalibration for Time Series Forecasting},
  author    = {Zhong, Siru and Meng, Zhao and Fu, Haohuan and Li, Haoyang and Wen, Qingsong and Liang, Yuxuan},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## License & Acknowledgments

Released under the [Apache License 2.0](LICENSE). This codebase builds upon [BasicTS](https://github.com/GestaltCogTeam/BasicTS) (Apache-2.0); see [`NOTICE`](NOTICE) for full third-party attribution. Individual baseline models under [`src/basicts/models/`](src/basicts/models/) adapt their respective open-source releases as cited in each file header.
