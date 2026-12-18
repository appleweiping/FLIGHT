<div align="center">

# FLIGHT: Fly-Connectome Inhibition-Gated Heterogeneous Timescale Networks

**Compiling the Adult *Drosophila* Whole-Brain (`FlyWire v783`) and Retinotopic Optic-Lobe (`FlyVis`) Connectomes into a Differentiable Multi-Domain & Continual Learning Substrate**

[![Connectome](https://img.shields.io/badge/FlyWire_v783-139%2C248_Neurons_%7C_54.49M_Synapses-0f766e)](https://doi.org/10.5281/zenodo.10676866)
[![Optic Lobe](https://img.shields.io/badge/FlyVis-65_Cell_Types_%7C_8%2C087_Col_Synapses-0284c7)](https://github.com/TuragaLab/flyvis)
[![ARIS Audited](https://img.shields.io/badge/ARIS_Submission_Audit-12%2F12_Verified_(Exit_0)-16a34a)](research/EXPERIMENT_AUDIT.md)
[![Interactive Demo](https://img.shields.io/badge/Demo-FastAPI_PyTorch_%2B_Interactive_HTML5-7c3aed)](docs/index.html)

</div>

<p align="center">
  <img src="assets/flight_framework.png" width="100%" alt="FLIGHT Biophysical Connectome Framework Architecture" />
</p>

---

## Overview

Directly embedding empirical connectome adjacency matrices as unsigned, uniform-timescale neural network masks triggers **topological null collapse**: on delayed multi-step reasoning, unsigned homogeneous connectome RNNs actively underperform degree-preserving Maslov–Sneppen random rewirings of the exact same biological graph (`11.46%` vs. `31.48% ± 13.35%`, **`-20.03 pp`**, rank `20/21`), while pure optic-lobe models lack central working-memory circuits for sequential streams and replay-free continual learning.

**FLIGHT** (**FL**y-Connectome **I**nhibition-**G**ated **H**eterogeneous **T**imescale Networks) resolves this collapse by deterministically compiling **FlyWire v783** (`139,248` proofread neurons, `54,492,922` synapses $\to$ `N = 384` mesoscale populations covering `23,343` central and sensory projection neurons across `9,762` directed edges, `6.62%` wiring density, and `3,680,323` synapses) jointly with the **65-cell-type FlyVis** retinotopic column connectome (`8,087.25` synapses/column) through three coupled biophysical operators:

1. **Dale-Signed Conductance Compiler (`DSCC`, [`flight/connectome/compiler.py`](flight/connectome/compiler.py))**: Compiles synapse counts via power-law dendritic compression ($S_{ij}^{0.45}$) and proximal/distal row-$L_2$ normalization alongside Eckstein electron-microscopy neurotransmitter polarities (`+1` ACh / non-inhibitory DA/5-HT; `-1` GABA / Glut) and resting-leak presynaptic glutamatergic divisive shunting. Proves $2^N$ sign-gauge breaking, single-neurotransmitter column-sign operator disjointness (**Proposition 3.1**), and a $>26\sigma$ boost in positive-orthant surrogate non-normal E/I transient amplification (**Proposition 3.2**, $G_{\max}=5.504\times$ vs. $1.000\times$ unsigned).
2. **Heterogeneous Multi-Timescale Dynamics (`HMTD`, [`flight/modules/dynamics.py`](flight/modules/dynamics.py))**: Couples a 65-cell-type Weber–Fechner R1–R8 FlyVis stem to four neuropil-stratified leak compartments—fast Optic/Sensory Afferents ($\bar{\alpha}_0=0.758$), medium Central Complex ring attractors ($\bar{\alpha}_1=0.310$), slow Mushroom Body Kenyon Cells ($\bar{\alpha}_2=0.075$) regulated by global GABAergic APL $12\%$ $k$-winner-take-all sparse inhibition, and premotor Descending Outputs ($\bar{\alpha}_3=0.477$).
3. **Dopaminergic Three-Factor Eligibility Plasticity (`DTEP`, [`flight/modules/plasticity.py`](flight/modules/plasticity.py))**: Routes innate 2D visual features via a parallel $\text{VPN}\to\text{LH}$ projection while modulating associative $\text{KC}\to\text{MBON}$ compartments ($M=64$) through PAM/PPL1 dopaminergic surprise signals ($\boldsymbol{\delta}_{\text{DA}}$) and zero-replay zonal homeostatic cosine consolidation.

---

## Key Empirical Highlights (`Suites E1–E8`)

<p align="center">
  <img src="assets/fig1_teaser.png" width="48%" alt="21-Graph Topological Collapse Reversal & Cross-Domain Profile" />
  <img src="assets/fig3_topology_spectrum.png" width="49%" alt="Non-Normal E/I Surrogate Spectrum & 21-Graph Ensemble" />
</p>

- **Reversing 21-Graph Topological Null Collapse (`Suite E5`)**: Across `1` empirical FlyWire v783 graph and `20` Maslov–Sneppen degree- and presynaptic-weight-preserving rewired graphs (`shared seed=42`), FLIGHT flips the anatomical graph from **`-20.03 pp`** collapse (`MaleCNS-Unsigned`, rank `20/21`) to **`+26.51 pp`** above the 20-rewire mean (`74.48%` vs. `47.97% ± 26.93%`, 95% CI `[+14.97, +37.73]`, rank `6/21`) — a **`+46.54 pp`** paired topological reversal, while leading all biological/connectome baselines over 3 seeds (`63.02% ± 28.36%` vs. `Rewire_00` `27.26% ± 14.09%` and `Sign-Shuffled` `16.15% ± 6.65%`).
- **`#1/9` Overall on Clinical Biomedical Transfer (`Suite E3`)**: Ranks **`#1/9` across every PathMNIST metric** (`82.36%` Top-1, `76.52%` Macro-F1, `97.41%` AUROC — beating dense `ResNet-Compact` by **`+4.87 pp`**) and **`#1/9` overall on PneumoniaMNIST Macro-AUROC** (`95.75% ± 0.66%`).
- **Low-Data Vision & 75-Condition Procedural OOD Robustness (`Suites E1–E2`)**: Achieves `53.93%` clean CIFAR-10 (`5,000` train) and `37.72%` across all `15 × 5 = 75` procedural CIFAR-10-C conditions (`70.03%` OOD retention), beating all end-to-end central-connectome, liquid (`CfC`), and spiking (`LIF-SNN`) baselines by `+9.16` to `+15.30 pp` clean and `+7.93` to `+12.39 pp` OOD, and outperforming `ResNet-Compact` by **`+7.27 pp`** on severe contrast attenuation (`34.30%` vs. `27.03%`).
- **`#1/11` Lowest Replay-Free Continual Forgetting (`Suite E6`)**: On 5-task class-incremental Split-CIFAR-10 (`buffer = 0`), achieves **`40.79% ± 5.14%` forgetting** (`37.32%` AIA, `#1` across all 11 methods) — **`-39.33 pp`** lower forgetting than `ResNet + Online EWC` (`80.12%`) and **`-22.69 pp`** lower than symmetric post-Task-0 frozen `FLIGHT w/o DTEP` (`63.48%`).
- **Virtual Neurogenetics Double Dissociation & Acute Cell-Loss Resilience (`Suite E8`, `seed=42`)**: Zero-retraining `100%` virtual Kenyon Cell ablation spares innate static CIFAR-10 recognition (`55.50% -> 55.30%`) via parallel `VPN -> LH` projections while dynamically abolishing delayed `Grounded-FlyComp` (`70.83% -> 0.52%`) despite an active `Comp-0 -> CX -> Out` recurrent pathway, phenocopying hydroxyurea MB ablation in living *Drosophila*. Under acute `60%` random neuron death across all pathways (including `VPN -> LH`), FLIGHT retains **`45.60%`** (`82.16%` of intact accuracy), surpassing intact `0%`-loss `MaleCNS-Unsigned` (`44.40%`) and `ConnectomeX` (`40.30%`).

<p align="center">
  <img src="assets/fig4_ood_and_efficiency.png" width="48%" alt="Procedural CIFAR-10-C OOD & Low-Data Scaling" />
  <img src="assets/fig5_lesions_cka_qualitative.png" width="49%" alt="Virtual Neurogenetics Lesions, Fault Tolerance, CKA & Qualitative Cases" />
</p>

---

## Verified Quantitative Benchmark Summary (`3 Seeds {42, 137, 2027}`)

| Architecture | Params | CIFAR-10 (`E1`) | CIFAR-10-C (`E2`, 75 cond.) | PathMNIST (`E3` Acc / AUROC) | Pneumonia (`E3` AUROC / Acc) | psMNIST (`E4`, 49-step) | FlyComp (`E5`, 4-Ineq) | Split-CIFAR Forgetting (`E6` $\downarrow$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ConnectomeX` | 356K | 41.17 ± 1.63 | 27.49 ± 1.48 | 73.65 / 95.32 | 94.15 / 84.19 | 64.93 ± 0.51 | 50.17 ± 31.10 | 78.60 ± 4.91 |
| `MaleCNS-Unsigned` | 116K | 44.33 ± 1.97 | 28.85 ± 1.24 | 75.56 / 96.32 | 94.37 / 84.19 | 80.48 ± 0.78 | 41.32 ± 33.87 | 73.17 ± 5.29 |
| `FlyGM-GNN` | 296K | 44.77 ± 0.76 | 29.79 ± 0.51 | 77.50 / 96.81 | 94.28 / 84.62 | 74.12 ± 0.75 | 34.03 ± 11.43 | — |
| `FlyVis-DMN (Optic Only)` | 440K | **54.77 ± 1.07** | **39.47 ± 0.89** | 81.15 / 97.37 | 95.52 / 84.46 | *N/A (2D only)* | *N/A (2D only)* | *N/A* |
| `CfC-Liquid` | 380K | 43.37 ± 1.46 | 29.51 ± 1.15 | 77.12 / 96.59 | 94.86 / **85.10** | **87.38 ± 0.55** | 2.60 ± 2.90 | 77.77 ± 5.80 |
| `LIF-SNN` | 316K | 38.63 ± 1.50 | 25.33 ± 1.12 | 67.24 / 94.36 | 92.81 / 84.13 | 85.42 ± 0.58 | 41.15 ± 29.04 | 77.96 ± 6.67 |
| `BioESN` | 342K | 51.07 ± 0.49 | 32.84 ± 0.44 | — | — | 82.08 ± 0.75 | 20.66 ± 23.04 | — |
| **`FLIGHT (Ours)`** | **436K** | 53.93 ± 2.21 | 37.72 ± 0.69 | **82.36 / 97.41** | **95.75** / 82.21 | 86.47 ± 0.23 | **63.02 ± 28.36** | **40.79 ± 5.14** |
| *`ResNet-Compact / GRU` (Dense)* | 338K | *60.63 ± 1.85* | *38.73 ± 0.48* | *77.49 / 96.17* | *94.56 / 83.23* | *90.37 ± 0.95* | *100.00 ± 0.00* | *80.54 (80.12 EWC)* |
| *`ViT-Compact` (Dense)* | 240K | *42.23 ± 0.95* | *32.72 ± 0.74* | *81.94 / 97.28* | *94.97 / 85.79* | *90.50 ± 0.05* | *100.00 ± 0.00* | *78.33 ± 6.13* |

### Ablation & Graph-Null Specificity (`Suite E7`, 3 Seeds)

| Configuration | CIFAR-10 Clean (%) | CIFAR-10-C OOD (%) | Grounded-FlyComp (%) | Mechanistic Role |
| :--- | :---: | :---: | :---: | :--- |
| **`FLIGHT (Full Anatomical)`** | **53.93 ± 2.21** | 37.72 ± 0.69 | 63.02 ± 28.36 | Full compiled FlyWire v783 + FlyVis (`59.51%` compartment segregation) |
| `w/o Heterogeneous Timescales` ($\alpha=0.50$) | 52.87 ± 2.57 | 38.72 ± 0.75 | 27.78 ± 24.99 | `-35.24 pp` working-memory erasure without slow KC band ($\bar{\alpha}_2=0.075$) |
| `w/o Mushroom Body APL k-WTA` | 53.30 ± 1.56 | 37.87 ± 0.56 | 21.01 ± 12.33 | `-42.01 pp` representational overlap collapse without $12\%$ $k$-WTA |
| `w/o Divisive Shunting` ($\beta=0$) | 52.73 ± 1.70 | 38.28 ± 0.87 | 58.16 ± 15.18 | `-1.20 pp` low-data clean generalization drop |
| `w/o Dale & Shunting` ($\boldsymbol{\Theta}\in\mathbb{R}^{\|\mathcal{E}\|}$) | 51.23 ± 2.40 | 38.09 ± 1.07 | **83.16 ± 4.18** | Mixed column signs aid synthetic sequence fit (`-2.70 pp` CIFAR-10, loses polarity identifiability) |
| `w/o Dopaminergic DTEP` | 53.40 ± 1.37 | 38.30 ± 0.42 | 64.93 ± 15.18 | Continual Split-CIFAR-10 forgetting jumps `40.79% -> 63.48%` (`-5.21 pp` AIA) |
| `Sign-Shuffled Null` | 53.77 ± 2.08 | 39.21 ± 0.85 | 16.15 ± 6.65 | `-46.87 pp` collapse when empirical ACh/GABA/Glut polarities are scrambled |
| `Deg.-Pres. Rewired (Rewire_00)` | 52.93 ± 2.25 | 36.66 ± 0.48 | 27.26 ± 14.09 | `-35.76 pp` collapse (`29.22%` segregation) from scrambled heavy-tailed hub bottlenecks |
| `Erdős–Rényi Random (ER-Null)` | **54.60 ± 1.05** | **39.43 ± 0.78** | 63.19 ± 8.07 | Destroys biological degree sequence (`26.42%` segregation); FlyWire motifs match Poisson fan-in |

---

## Three 2027 Top-Conference Manuscripts & ARIS Submission Audits

All three venue-tailored manuscripts were compiled with `latexmk` (`0` BibTeX or LaTeX reference warnings, strict main-body page compliance) and independently audited across **1,651 verified quantitative claims** and **301 citation contexts** under `--assurance submission`:

| Target Venue | Compiled PDF & LaTeX Source | Main / Total Pages | `proof-checker` | `paper-claim-audit` | `citation-audit` | `kill-argument` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **ICML 2027** | [`papers/icml2027/main.pdf`](papers/icml2027/main.pdf) ([`main.tex`](papers/icml2027/main.tex)) | `7.6 / 8` (`14` total) | [`WARN (0 Major+)`](papers/icml2027/PROOF_AUDIT.md) | [`PASS (597/597)`](papers/icml2027/PAPER_CLAIM_AUDIT.md) | [`PASS (40/40)`](papers/icml2027/CITATION_AUDIT.md) | [`WARN (0 Unresolved)`](papers/icml2027/KILL_ARGUMENT.md) |
| **ICCV 2027** | [`papers/iccv2027/main.pdf`](papers/iccv2027/main.pdf) ([`main.tex`](papers/iccv2027/main.tex)) | `7.0 / 8` (`11` total) | [`WARN (0 Major+)`](papers/iccv2027/PROOF_AUDIT.md) | [`PASS (545/545)`](papers/iccv2027/PAPER_CLAIM_AUDIT.md) | [`PASS (41/41)`](papers/iccv2027/CITATION_AUDIT.md) | [`WARN (0 Unresolved)`](papers/iccv2027/KILL_ARGUMENT.md) |
| **NeurIPS 2027** | [`papers/neurips2027/main.pdf`](papers/neurips2027/main.pdf) ([`main.tex`](papers/neurips2027/main.tex)) | `8.2 / 9` (`17` total) | [`WARN (0 Major+)`](papers/neurips2027/PROOF_AUDIT.md) | [`PASS (509/509)`](papers/neurips2027/PAPER_CLAIM_AUDIT.md) | [`PASS (40/40)`](papers/neurips2027/CITATION_AUDIT.md) | [`WARN (0 Unresolved)`](papers/neurips2027/KILL_ARGUMENT.md) |

---

## Quickstart, Interactive Demo, & Reproducibility

### 1. Environment & Unit Tests
```bash
git clone https://github.com/appleweiping/FLIGHT.git
cd FLIGHT
pip install torch torchvision numpy scipy scikit-learn matplotlib pillow fastapi uvicorn httpx
python tests/test_flight.py
```

### 2. Launch the Interactive Connectome & Virtual Neurogenetics Explorer
- **Zero-Server Standalone HTML5 Explorer**: Open [`docs/index.html`](docs/index.html) directly in any browser to inspect the 72-hub / 200-tract empirical FlyWire sub-circuit, simulate zero-retraining virtual neurogenetic lesions across real CIFAR-10-C and MedMNIST test samples, and explore the 21-graph Maslov–Sneppen shift.
- **Live PyTorch FastAPI Inference & Lesion Server**:
  ```bash
  uvicorn demo.server:app --host 127.0.0.1 --port 8765
  ```
  The web UI at [`docs/index.html`](docs/index.html) automatically connects to `/api/health` and `/api/lesion` to execute real-time PyTorch forward passes over [`e1_seed0_FLIGHT.pt`](results/checkpoints/e1_seed0_FLIGHT.pt), [`e5_seed0_FLIGHT.pt`](results/checkpoints/e5_seed0_FLIGHT.pt), and [`e1_seed0_ConnectomeX.pt`](results/checkpoints/e1_seed0_ConnectomeX.pt).

### 3. Reproduce Connectome Compilation, Experiments (`E1–E8`), & Figures
```bash
# Compile empirical FlyWire v783 (Zenodo 10676866) + FlyVis into data/connectome/compiled_flywire_v783_flyvis.npz
python scripts/compile_connectome.py

# Run benchmark & virtual neurogenetics suites (E1-E8) and regenerate publication vector figures
python scripts/run_all_experiments.py --suite all
python scripts/generate_figures.py
```

---

## Repository Structure

```text
FLIGHT/
├── assets/                     # Pure-#FFFFFF framework architecture diagram & vector plots (Fig. 1, 3, 4, 5)
├── data/connectome/            # Compiled FlyWire v783 + FlyVis substrate & 20 Maslov-Sneppen rewires (.npz + metadata)
├── demo/server.py              # Live FastAPI + PyTorch inference & virtual neurogenetics lesion API
├── docs/index.html             # Self-contained HTML5 interactive connectome & double-dissociation explorer
├── flight/
│   ├── connectome/             # FlyWire v783 + FlyVis loader, Maslov-Sneppen nulls, & DSCC compiler
│   ├── modules/                # HMTD multi-timescale dynamics, DTEP dopaminergic plasticity, & FLIGHTNetwork
│   ├── baselines/              # ConnectomeX, FlyVis-DMN, MaleCNS-Unsigned, FlyGM-GNN, CfC, LIF-SNN, BioESN, ResNet, ViT
│   └── benchmarks/             # CIFAR-10/10-C (75 conditions), MedMNIST, sCIFAR/psMNIST, Grounded-FlyComp, Split-CIFAR-10
├── papers/
│   ├── icml2027/               # Compiled ICML 2027 manuscript + PROOF/CLAIM/CITATION/KILL_ARGUMENT audits
│   ├── iccv2027/               # Compiled ICCV 2027 manuscript + PROOF/CLAIM/CITATION/KILL_ARGUMENT audits
│   └── neurips2027/            # Compiled NeurIPS 2027 manuscript (with Checklist) + all 4 ARIS submission audits
├── research/                   # Literature novelty matrix, 2-round ARIS experiment audits, & 41 verified references
├── results/                    # Complete 3-seed JSON metrics across Suites E1-E8 + demo PyTorch checkpoints
├── scripts/                    # Connectome compilation, multi-suite runner, & publication figure generator
└── tests/test_flight.py        # Deterministic unit & theoretical property test suite
```

---

## Citation

```bibtex
@inproceedings{flight2027connectome,
  title     = {{FLIGHT}: Fly-Connectome Inhibition-Gated Heterogeneous Timescale Networks},
  author    = {FLIGHT Research Contributors},
  booktitle = {Preprint / Conference Submission},
  year      = {2027}
}
```
