# EXPERIMENT_PLAN: FLIGHT Multi-Benchmark & Topological Null Suite

**Evaluation Integrity Declaration**: All 6 benchmarks use **`real_gt`** (official torchvision CIFAR-10, deterministic Hendrycks CIFAR-10-C transforms, official MedMNIST v2 clinical labels, deterministic held-out commuted operand splits & held-out channel-pair compositional grounding records following Cho et al. 2026). Zero synthetic model-derived ground truth, zero prediction-normalized scores.

## 1. Empirical Connectome Compilation (`scripts/compile_connectome.py`)
- **Primary Source 1**: FlyWire v783 Proofread Adult Brain Connectome (`Zenodo 10676866`: `proofread_connections_783.feather`, `per_neuron_neuropil_count_pre_783.feather`, `proofread_root_ids_783.npy`) merged by `root_id` with `Supplemental_file1_neuron_annotations.tsv` (`flyconnectome/flywire_annotations`).
- **Primary Source 2**: FlyVis Optic-Lobe Retinotopic Connectome (`TuragaLab/flyvis`: `fib25-fib19_v2.2.json`, 64 visual cell types across ON/OFF Lamina-Medulla-Lobula-Lobula Plate pathways).
- **Compiled Representation**:
  - Full-brain statistics extracted across all 139,255 proofread neurons & ~50M synapses (reciprocity, neurotransmitter distribution, neuropil transitions, rich-club & motif counts).
  - Differentiable Cell-Type & Neuropil Population Super-Graph compiled directly from the real proofread FlyWire cell-type connectivity matrix (retaining top proofread annotated cell-type populations spanning Optic Lobe [OL], Central Complex [CX], Mushroom Body [MB: Calyx/KC/APL/MBON/DAN], Lateral Horn/Central Brain [CB], and Sensorimotor Projection pathways, with exact empirical synapse-weighted adjacency, real neurotransmitter polarity `ACh`/`GABA`/`Glut`/`DA`/`OA`/`5-HT`, and 20 Maslov–Sneppen directed degree-preserving rewired null graphs!).

## 2. Experimental Matrix & Seed Protocol

| Exp ID | Benchmark | Dataset / Protocol | Seeds / Graphs | Metrics | Output JSON |
|---|---|---|---|---|---|
| `E1` | Natural Vision & Data Efficiency | `CIFAR-10` (10%, 25%, 50%, 100% splits) | 3 seeds $\times$ 11 methods | Top-1 Acc, Params, SOPs | `results/e1_vision_cifar10.json` |
| `E2` | OOD Sensory Corruption | `CIFAR-10-C` (15 corruptions $\times$ 5 severities) | 3 seeds $\times$ 11 methods | Corrupt Acc, `mCE`, `rAcc`, Per-Category Acc | `results/e2_ood_cifar10c.json` |
| `E3` | Biomedical Generalization | `PathMNIST` & `PneumoniaMNIST` (`MedMNIST v2`) | 3 seeds $\times$ 9 methods | Top-1 Acc, Macro-AUROC, Macro-F1 | `results/e3_biomedical_medmnist.json` |
| `E4` | Temporal Sequential Vision | `sCIFAR-10` (32-step row stream) & `psMNIST` | 3 seeds $\times$ 9 methods | Top-1 Acc, Convergence Epochs | `results/e4_temporal_stream.json` |
| `E5` | Grounded Relational & Arithmetic | `Bounded-Addition` ($a+b\le 100$, carry holdout) & `Grounded-FlyComp` (4-inequality paired reversal + sensory shuffle + counterfactuals) | 3 seeds + 20-rewire ensemble | Exact Acc, Carry Acc, Paired 4-Ineq %, Shuffle Drop, $\hat{r}_{20}$ | `results/e5_grounded_reasoning.json` |
| `E6` | Replay-Free Continual Learning | `5-Task Split-CIFAR-10` (class-incremental, 0 replay) | 3 seeds $\times$ 9 methods | Average Incremental Acc (`AIA`), Forgetting (`BWT`) | `results/e6_continual_splitcifar.json` |
| `E7` | Module Ablation & Null Dissection | Full 2$\times$2$\times$2 factorial (`DSCC`, `HMTD`, `DTEP`) $\times$ (`Anatomical`, `DegPres-20`, `SignShuffle`) | 3 seeds + 20-rewire ensemble | All headline endpoints + $\hat{r}_{20}$ + Bootstrap 95% CI | `results/e7_ablations_and_nulls.json` |
| `E8` | Deep Diagnostics, Theory & Lesions | Virtual Neurogenetics (`APL`, `KC`, `DAN`, `CX` lesions), Neuron Dropout (0–60%), Hyperparameter Surfaces, Jacobian Spectrum & CKA | Deterministic + 3 seeds | Spectral Radius, Henrici Non-Normality, CKA, Lesion $\Delta$Acc | `results/e8_theory_lesions_diagnostics.json` |
