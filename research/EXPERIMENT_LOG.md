# FLIGHT Master Experiment Tracker & Empirical Log

- **Status**: `DONE` (8/8 Benchmark Suites `E1`–`E8` + Connectome Structural Diagnostics 100% Completed)
- **Compiled Mesoscale Connectome**: `384`-population stratified FlyWire v783 substrate (`23,343` / `139,248` proofread neurons, `9,762` directed edges, `6.62%` edge density, `3,680,323` synapses) + `65`-cell-type FlyVis optic lobe + `20` Maslov–Sneppen directed degree- & presynaptic-weight-preserving rewired graphs.
- **Seeds**: `[42, 137, 2027]` (`3` independent random seeds across `E1`–`E7`; `seed=42` shared initialization across the `21`-graph Dhiman ensemble in `E5`, `E8B`/`E8C` checkpoint lesions with `3` random dropout masks per rate in `E8C`, and `E8D` `26`-epoch sensitivity sweeps).

## Suite Completion & Evaluation-Type Matrix

| Suite | Result Artifact | Status | Eval Type | Tested Scope & Protocol |
|---|---|---|---|---|
| Structural | `results/connectome_structural_diagnostics.json` | `DONE` | `self_supervised_proxy` | Graph motif, path, & degree diagnostics on FlyWire v783 (`384` pops, `6.62%` density) + `20` rewires |
| `E1` | `results/e1_vision_cifar10.json` | `DONE` | `real_gt` | Official `CIFAR-10` low-data split (`5,000` train / `1,000` val / `1,000` test, `10` ep, `3` seeds), `13` models + `10%/25%/50%/100%` label fractions |
| `E2` | `results/e2_ood_cifar10c.json` | `DONE` | `real_gt` | `1,000`-image `CIFAR-10` test split across `15` deterministic procedural corruptions × `5` severities = `75` conditions (`3` seeds) |
| `E3` | `results/e3_biomedical_medmnist.json` | `DONE` | `real_gt` | `MedMNIST v2` (`3` seeds, `8` ep): `PathMNIST` (`5,000` train / `7,180` official test) & `PneumoniaMNIST` (`4,708` full train / `624` official test) |
| `E4` | `results/e4_temporal_stream.json` | `DONE` | `real_gt` | Chunked sequential visual streams (`5,000` train / `2,000` test, `12` ep, `3` seeds): `32`-step row `sCIFAR-10` (`D=96`) & `49`-step `16`-px patch `psMNIST` (`D=16`) |
| `E5` | `results/e5_grounded_reasoning.json` | `DONE` | `real_gt_and_deterministic_simulation` | `Bounded-Addition` (`5,151` exact arithmetic pairs, `real_gt`) + `Grounded-FlyComp` (`8`-step delayed deterministic mechanosensory-grammar simulation, `3` seeds) + `21`-graph seed-`42` Dhiman test |
| `E6` | `results/e6_continual_splitcifar.json` | `DONE` | `real_gt` | `5`-task replay-free (`replay_buffer_size = 0`) single-head `Split-CIFAR-10` (`500` train / `200` test per class, `5` ep/task, `3` seeds, `11` methods incl. symmetric ablations & `ResNet_Online_EWC`) |
| `E7` | `results/e7_ablations_and_nulls.json` | `DONE` | `real_gt` | `9` component & topological/polarity configurations (`3` seeds) across `CIFAR-10`, procedural `CIFAR-10-C`, and `Grounded-FlyComp` |
| `E8` | `results/e8_theory_lesions_diagnostics.json` | `DONE` | `mixed_real_gt_and_structural_diagnostics` | `E8A`/`E8E` Jacobian & CKA (`self_supervised_proxy`); `E8B` dual `CIFAR-10`/`Grounded-FlyComp` lesions, `E8C` full-pathway `0%–60%` dropout, & `E8D` sweeps (`real_gt` / deterministic sim) |

## E1 & E2: Clean CIFAR-10 (5,000-Sample Split) and 75-Condition Procedural CIFAR-10-C OOD

| Method | Params | Clean Top-1 (%) | Clean Macro-F1 (%) | CIFAR-10-C Mean Acc (%) | Raw uCE (%) | OOD Retention (%) | Norm mCE (vs ResNet=100) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `FLIGHT` | 436,411 | 53.93 ± 2.21 | 52.54 ± 2.94 | 37.72 ± 0.69 | 62.28 ± 0.69 | 70.03 ± 3.15 | 102.77 ± 1.11 |
| `ConnectomeX` | 225,450 | 41.17 ± 1.17 | 41.10 ± 1.18 | 27.49 ± 0.35 | 72.51 ± 0.35 | 66.83 ± 2.62 | 120.52 ± 0.43 |
| `MaleCNS_Unsigned_RNN` | 115,836 | 44.33 ± 1.10 | 43.39 ± 1.40 | 28.85 ± 0.56 | 71.15 ± 0.56 | 65.08 ± 0.59 | 117.91 ± 1.07 |
| `FlyGM_GNN` | 318,866 | 44.77 ± 3.67 | 43.90 ± 3.63 | 29.79 ± 2.36 | 70.21 ± 2.36 | 66.55 ± 0.64 | 116.33 ± 4.28 |
| `FlyVis_DMN` | 439,525 | 54.77 ± 1.72 | 53.83 ± 1.63 | 39.47 ± 0.57 | 60.53 ± 0.57 | 72.09 ± 1.21 | 99.60 ± 1.00 |
| `CfC_Liquid` | 562,458 | 38.63 ± 1.98 | 37.84 ± 1.90 | 25.33 ± 0.88 | 74.67 ± 0.88 | 65.64 ± 2.59 | 124.21 ± 1.42 |
| `LIF_SNN` | 295,450 | 42.27 ± 1.93 | 41.32 ± 1.87 | 28.28 ± 1.00 | 71.72 ± 1.00 | 66.92 ± 1.07 | 119.09 ± 1.84 |
| `BioESN` | 156,762 | 51.07 ± 2.92 | 50.71 ± 3.03 | 32.84 ± 1.48 | 67.16 ± 1.48 | 64.34 ± 0.83 | 110.68 ± 2.74 |
| `ResNet_Compact` | 338,090 | 60.63 ± 0.67 | 60.35 ± 0.73 | 38.73 ± 0.17 | 61.27 ± 0.17 | 63.88 ± 0.98 | 100.00 ± 0.25 |
| `DeiT_Compact` | 236,554 | 42.23 ± 0.75 | 41.74 ± 0.94 | 32.72 ± 0.42 | 67.28 ± 0.42 | 77.48 ± 0.80 | 112.10 ± 0.76 |
| `FLIGHT_DegPres_Rewire` | 436,411 | 52.93 ± 2.20 | 52.17 ± 2.00 | 36.66 ± 2.39 | 63.34 ± 2.39 | 69.24 ± 3.27 | 104.47 ± 4.10 |
| `FLIGHT_SignShuffle_Null` | 436,411 | 52.03 ± 1.59 | 51.07 ± 1.38 | 37.22 ± 0.70 | 62.78 ± 0.70 | 71.56 ± 1.36 | 103.70 ± 1.33 |
| `FLIGHT_ER_Null` | 436,411 | 54.60 ± 1.05 | 53.88 ± 1.21 | 39.43 ± 0.78 | 60.57 ± 0.78 | 72.24 ± 2.57 | 99.88 ± 1.22 |

- **Metabolic Sparsity (`E1` `active_neuron_fraction_pct` / `mb_sparsity_pct`)**: Anatomical `FLIGHT` activates `65.05%` of the 384 populations (Mushroom Body KC sparsity `76.04%`) vs. `70.25%` active populations in `FLIGHT_DegPres_Rewire` (`-5.20 pp` lower active fraction).

### E1 Label-Efficiency Curve (Clean Top-1 %, 3-Seed Mean ± Std)

| Method | 10% Labels (500) | 25% Labels (1,250) | 50% Labels (2,500) | 100% Labels (5,000) |
|---|---:|---:|---:|---:|
| `FLIGHT` | 28.83 ± 0.93 | 34.83 ± 1.66 | 46.90 ± 1.11 | 53.93 ± 2.21 |
| `ConnectomeX` | 25.10 ± 0.82 | 33.63 ± 1.57 | 37.90 ± 2.07 | 41.17 ± 1.17 |
| `MaleCNS_Unsigned_RNN` | 30.70 ± 1.28 | 35.80 ± 1.39 | 40.83 ± 1.04 | 44.33 ± 1.10 |
| `CfC_Liquid` | 23.70 ± 0.36 | 29.17 ± 2.93 | 33.13 ± 1.78 | 38.63 ± 1.98 |
| `ResNet_Compact` | 34.77 ± 3.12 | 44.87 ± 1.03 | 52.83 ± 2.87 | 60.63 ± 0.67 |
| `DeiT_Compact` | 27.17 ± 0.60 | 32.37 ± 1.76 | 37.17 ± 1.30 | 42.23 ± 0.75 |

## E3: Biomedical Cross-Domain Generalization (MedMNIST v2)

| Method | PathMNIST Acc (%) | PathMNIST Macro-F1 (%) | PathMNIST AUROC (%) | PneumoniaMNIST Acc (%) | PneumoniaMNIST Macro-F1 (%) | PneumoniaMNIST AUROC (%) |
|---|---:|---:|---:|---:|---:|---:|
| `FLIGHT` | 82.36 ± 2.24 | 76.52 ± 3.23 | 97.41 ± 0.55 | 82.21 ± 0.58 | 78.39 ± 0.81 | 95.75 ± 0.66 |
| `ConnectomeX` | 76.30 ± 2.56 | 69.64 ± 3.27 | 96.05 ± 0.54 | 83.33 ± 0.89 | 80.97 ± 1.22 | 94.01 ± 0.36 |
| `MaleCNS_Unsigned_RNN` | 77.50 ± 1.71 | 71.31 ± 1.90 | 96.42 ± 0.31 | 82.32 ± 2.55 | 78.62 ± 3.83 | 94.85 ± 0.38 |
| `FlyGM_GNN` | 73.65 ± 4.30 | 68.30 ± 4.98 | 93.99 ± 1.75 | 82.75 ± 0.37 | 79.28 ± 0.57 | 94.64 ± 0.61 |
| `FlyVis_DMN` | 81.15 ± 1.63 | 75.73 ± 1.92 | 97.24 ± 0.22 | 81.94 ± 0.24 | 77.96 ± 0.28 | 95.52 ± 0.17 |
| `CfC_Liquid` | 75.65 ± 2.16 | 69.24 ± 4.45 | 94.92 ± 0.33 | 85.10 ± 1.37 | 82.63 ± 1.93 | 95.25 ± 0.44 |
| `LIF_SNN` | 75.50 ± 1.12 | 70.60 ± 0.68 | 95.89 ± 0.50 | 82.85 ± 1.21 | 79.48 ± 1.72 | 94.65 ± 0.49 |
| `ResNet_Compact` | 77.49 ± 2.71 | 72.31 ± 2.77 | 95.62 ± 0.42 | 85.36 ± 1.14 | 82.78 ± 1.45 | 94.56 ± 0.99 |
| `DeiT_Compact` | 73.68 ± 1.53 | 67.06 ± 1.50 | 95.76 ± 0.26 | 85.79 ± 1.04 | 83.65 ± 1.37 | 94.97 ± 0.30 |

## E4: Chunked Sequential Visual Streams (32-Step sCIFAR-10 & 49-Step psMNIST)

| Method | sCIFAR-10 Acc (%) | sCIFAR-10 Macro-F1 (%) | sCIFAR-10 AUROC (%) | psMNIST Acc (%) | psMNIST Macro-F1 (%) | psMNIST AUROC (%) |
|---|---:|---:|---:|---:|---:|---:|
| `FLIGHT` | 37.93 ± 1.27 | 36.93 ± 1.69 | 82.69 ± 0.64 | 86.47 ± 0.23 | 86.42 ± 0.23 | 98.50 ± 0.12 |
| `ConnectomeX` | 34.87 ± 0.55 | 34.21 ± 0.31 | 81.18 ± 0.46 | 83.13 ± 0.38 | 83.06 ± 0.36 | 98.02 ± 0.09 |
| `MaleCNS_Unsigned_RNN` | 36.88 ± 0.69 | 36.19 ± 0.47 | 80.70 ± 0.62 | 80.48 ± 1.73 | 80.33 ± 1.85 | 97.46 ± 0.18 |
| `FlyGM_GNN` | 39.57 ± 1.16 | 39.11 ± 0.99 | 82.12 ± 0.26 | 84.33 ± 0.97 | 84.31 ± 0.95 | 98.23 ± 0.24 |
| `CfC_Liquid` | 32.17 ± 0.85 | 30.68 ± 0.98 | 78.75 ± 0.27 | 87.38 ± 0.55 | 87.35 ± 0.56 | 98.85 ± 0.03 |
| `LIF_SNN` | 33.15 ± 1.28 | 32.38 ± 1.63 | 79.47 ± 0.81 | 82.18 ± 0.68 | 82.12 ± 0.68 | 98.02 ± 0.14 |
| `BioESN` | 28.45 ± 1.35 | 28.07 ± 1.26 | 74.19 ± 0.45 | 81.77 ± 1.03 | 81.71 ± 1.05 | 97.87 ± 0.18 |
| `ResNet_Compact` | 46.92 ± 1.25 | 46.64 ± 1.20 | 86.59 ± 0.28 | 90.37 ± 0.95 | 90.34 ± 0.95 | 99.29 ± 0.06 |
| `DeiT_Compact` | 44.83 ± 1.53 | 44.35 ± 1.67 | 85.44 ± 0.41 | 90.48 ± 0.06 | 90.46 ± 0.07 | 99.24 ± 0.09 |

## E5: Grounded Compositional Reasoning (`Grounded-FlyComp`), `Bounded-Addition`, & 21-Graph Dhiman Test

| Method | Grounded-FlyComp 4-Ineq Paired (%) | Sensory-Shuffle Drop (pp) | Counterfactual 2-Pref (%) | Bounded-Addition Exact (%) | Carry(<100) (%) | Addition MAE |
|---|---:|---:|---:|---:|---:|---:|
| `FLIGHT` | 63.02 ± 28.36 | 64.58 ± 23.66 | 33.68 ± 6.26 | 98.06 ± 1.39 | 99.11 ± 0.84 | 0.10 ± 0.07 |
| `MaleCNS_Unsigned_RNN` | 41.32 ± 33.87 | 31.94 ± 27.11 | 15.28 ± 9.97 | 37.16 ± 6.95 | 38.00 ± 8.54 | 1.03 ± 0.17 |
| `ConnectomeX` | 50.17 ± 31.10 | 32.64 ± 18.90 | 42.01 ± 7.96 | 98.95 ± 0.64 | 99.78 ± 0.38 | 0.05 ± 0.02 |
| `FlyGM_GNN` | 34.03 ± 11.43 | 34.03 ± 9.85 | 35.42 ± 7.67 | 92.13 ± 1.35 | 96.11 ± 1.26 | 0.12 ± 0.03 |
| `CfC_Liquid` | 2.60 ± 2.90 | 0.69 ± 1.20 | 4.17 ± 4.17 | 94.15 ± 3.29 | 96.78 ± 0.69 | 0.11 ± 0.07 |
| `LIF_SNN` | 32.81 ± 29.04 | 29.17 ± 24.03 | 56.42 ± 0.80 | 56.61 ± 21.94 | 56.78 ± 21.86 | 0.59 ± 0.14 |
| `BioESN` | 25.35 ± 23.04 | 14.58 ± 25.26 | 19.97 ± 12.07 | 92.30 ± 1.00 | 93.89 ± 0.19 | 0.59 ± 0.05 |
| `ResNet_Compact` | 100.00 ± 0.00 | 85.42 ± 2.08 | 99.83 ± 0.30 | 93.94 ± 1.24 | 96.56 ± 0.51 | 0.12 ± 0.02 |
| `DeiT_Compact` | 100.00 ± 0.00 | 85.42 ± 2.08 | 100.00 ± 0.00 | 69.82 ± 1.61 | 70.11 ± 2.22 | 0.35 ± 0.02 |
| `FLIGHT_DegPres_Rewire` | 27.26 ± 14.09 | 22.22 ± 12.73 | 30.73 ± 5.63 | 98.19 ± 0.62 | 99.33 ± 0.33 | 0.07 ± 0.05 |
| `FLIGHT_SignShuffle_Null` | 16.15 ± 6.65 | 12.50 ± 3.61 | 18.06 ± 0.80 | 95.37 ± 5.11 | 97.22 ± 3.66 | 0.14 ± 0.09 |
| `FLIGHT_ER_Null` | 63.19 ± 8.07 | 63.89 ± 3.18 | 36.28 ± 0.30 | 98.48 ± 1.00 | 99.22 ± 0.51 | 0.08 ± 0.08 |

### E5 21-Graph Directed Degree- & Presynaptic-Weight-Preserving Ensemble (`shared_init_seed = 42`)
- **`FLIGHT_dale_multitimescale`**: `anatomical_score` = `74.48%`, `rewire_mean` = `47.97% ± 26.93%`, `mean_advantage_delta` = **`+26.51 pp`**, `bootstrap_95ci` = `[14.97, 37.73]`, `rank_position` = `6/21` (`finite_ensemble_rank_fraction` = `0.2857`).
- **`MaleCNS_unsigned_homogeneous`**: `anatomical_score` = `11.46%`, `rewire_mean` = `31.48% ± 13.35%`, `mean_advantage_delta` = **`-20.03 pp`**, `bootstrap_95ci` = `[-25.83, -14.32]`, `rank_position` = `20/21` (`finite_ensemble_rank_fraction` = `0.9524`).

## E6: Replay-Free 5-Task Class-Incremental Split-CIFAR-10 (`replay_buffer_size = 0`)

| Method | Average Incremental Acc (AIA %) | Final Average Acc (%) | Backward Transfer (BWT pp) | Average Forgetting (%) |
|---|---:|---:|---:|---:|
| `FLIGHT` | 37.32 ± 1.85 | 15.82 ± 1.07 | -40.79 ± 10.03 | 40.79 ± 10.03 |
| `FLIGHT_wo_DTEP` | 32.11 ± 0.95 | 15.00 ± 0.49 | -63.48 ± 3.37 | 63.48 ± 3.37 |
| `FLIGHT_wo_APL_kWTA` | 37.70 ± 1.81 | 15.85 ± 0.30 | -42.21 ± 11.84 | 42.21 ± 11.84 |
| `FLIGHT_Unfrozen_Naive` | 36.51 ± 0.57 | 16.08 ± 1.03 | -78.92 ± 2.13 | 78.92 ± 2.13 |
| `ResNet_Online_EWC` | 36.67 ± 0.22 | 15.10 ± 1.57 | -80.12 ± 0.35 | 80.12 ± 0.35 |
| `ConnectomeX` | 34.12 ± 0.58 | 14.27 ± 0.33 | -73.33 ± 0.86 | 73.33 ± 0.86 |
| `MaleCNS_Unsigned_RNN` | 33.79 ± 1.12 | 15.35 ± 0.17 | -73.44 ± 1.72 | 73.44 ± 1.72 |
| `CfC_Liquid` | 34.32 ± 0.91 | 15.23 ± 0.73 | -73.27 ± 0.79 | 73.27 ± 0.79 |
| `LIF_SNN` | 34.46 ± 0.44 | 14.72 ± 0.28 | -74.08 ± 0.29 | 74.08 ± 0.29 |
| `ResNet_Compact` | 37.04 ± 0.40 | 16.25 ± 0.50 | -80.54 ± 0.66 | 80.54 ± 0.66 |
| `DeiT_Compact` | 34.65 ± 1.19 | 15.67 ± 0.15 | -75.77 ± 1.57 | 75.77 ± 1.57 |

## E7: Systematic Component & Topological Ablation Matrix

| Configuration | Substrate | Clean CIFAR-10 (%) | CIFAR-10-C OOD (%) | Grounded-FlyComp 4-Ineq (%) |
|---|---|---:|---:|---:|
| `FLIGHT_Full` | `FlyWire_v783_Anatomical` | 53.93 ± 2.21 | 37.72 ± 0.69 | 63.02 ± 28.36 |
| `wo_Dale_Polarity` | `FlyWire_v783_Anatomical` | 51.23 ± 2.40 | 38.09 ± 1.60 | 83.16 ± 4.18 |
| `wo_Divisive_Shunting` | `FlyWire_v783_Anatomical` | 52.73 ± 0.51 | 37.51 ± 1.18 | 65.97 ± 15.18 |
| `wo_Heterogeneous_Timescales` | `FlyWire_v783_Anatomical` | 53.53 ± 2.67 | 38.72 ± 0.68 | 27.78 ± 24.99 |
| `wo_MushroomBody_APL_kWTA` | `FlyWire_v783_Anatomical` | 53.63 ± 1.10 | 37.87 ± 0.84 | 21.01 ± 12.33 |
| `wo_Dopaminergic_DTEP` | `FlyWire_v783_Anatomical` | 53.33 ± 0.46 | 38.43 ± 0.45 | 63.02 ± 15.18 |
| `DegPres_Rewired_Topology` | `DegPres_Rewire_00` | 52.93 ± 2.20 | 36.66 ± 2.39 | 27.26 ± 14.09 |
| `Sign_Shuffled_Connectome` | `Sign_Shuffled_Null` | 52.03 ± 1.59 | 37.22 ± 0.70 | 16.15 ± 6.65 |
| `Erdos_Renyi_Topology` | `Erdos_Renyi_Null` | 54.60 ± 1.05 | 39.43 ± 0.78 | 63.19 ± 8.07 |

## E8: Spectral Theory, Virtual Neurogenetics Lesions, Fault Tolerance, Sensitivity & CKA

### E8A: Jacobian Spectrum & Non-Normal Transient Energy Amplification
- `FLIGHT_dale_heterogeneous`: $\rho(W) = 4.199$, $\alpha(J) = 1.563$, $\omega(J) = 3.154$, Henrici $= 0.750$, Max Transient Gain = `5.504x`.
- `FLIGHT_dale_homogeneous`: $\rho(W) = 4.199$, $\alpha(J) = 1.600$, $\omega(J) = 3.042$, Henrici $= 0.731$, Max Transient Gain = `7.130x`.
- `Degree_preserving_20_rewires`: $\omega(J) = 2.221 \pm 0.035$, Max Transient Gain = `4.869 ± 0.560x` (min `4.220x`, max `6.147x`).
- `Sign_shuffled_heterogeneous`: $\omega(J) = 2.751$, Max Transient Gain = `2.053x`.
- `Erdos_Renyi_heterogeneous`: $\omega(J) = 1.760$, Max Transient Gain = `4.295x`.
- `Anatomical_unsigned_homogeneous`: $\omega(J) = 0.634$, Max Transient Gain = `1.000x`.

### E8B: Virtual Neurogenetics Lesions (Seed-0 CIFAR-10 & Seed-0 Grounded-FlyComp Double Dissociation)
- `Intact_FLIGHT`: Clean CIFAR-10 = `55.50%`, OOD (500-sample 75-cond subset) = `31.76%`, Grounded-FlyComp = `70.83%`
- `Silence_GABAergic_APL`: Clean CIFAR-10 = `54.70%`, OOD (500-sample 75-cond subset) = `31.70%`, Grounded-FlyComp = `1.04%`
- `Silence_Dopaminergic_DAN`: Clean CIFAR-10 = `55.30%`, OOD (500-sample 75-cond subset) = `31.71%`, Grounded-FlyComp = `42.71%`
- `Ablate_50pct_KenyonCells_MB`: Clean CIFAR-10 = `55.40%`, OOD (500-sample 75-cond subset) = `31.65%`, Grounded-FlyComp = `0.00%`
- `Ablate_100pct_KenyonCells_MB`: Clean CIFAR-10 = `55.30%`, OOD (500-sample 75-cond subset) = `30.82%`, Grounded-FlyComp = `0.52%`
- `Lesion_50pct_CentralComplex`: Clean CIFAR-10 = `55.10%`, OOD (500-sample 75-cond subset) = `31.38%`, Grounded-FlyComp = `1.04%`
- `Lesion_100pct_CentralComplex`: Clean CIFAR-10 = `54.40%`, OOD (500-sample 75-cond subset) = `31.38%`, Grounded-FlyComp = `0.00%`

### E8C: Acute Post-Training Full-Pathway Random Neuron-Dropout Fault Tolerance (`0%` → `60%`)
- `FLIGHT`: `0%`: `55.50%` → `10%`: `54.23%` → `20%`: `52.50%` → `30%`: `52.27%` → `40%`: `49.17%` → `50%`: `49.37%` → `60%`: `45.60%` (`-9.90 pp` drop).
- `MaleCNS_Unsigned_RNN`: `0%`: `44.40%` → `30%`: `41.67%` → `60%`: `36.43%` (`-7.97 pp` drop).
- `ConnectomeX`: `0%`: `40.30%` → `30%`: `39.03%` → `60%`: `36.83%` (`-3.47 pp` drop).

### E8D & E8E: Sensitivity Sweeps, CKA Geometry, & Learned Compartment Leaks
- `k-WTA` Sweep (26-ep `Grounded-FlyComp`): `0.04`: `37.50%`, `0.08`: `40.10%`, `0.12`: `53.12%`, `0.25`: `38.02%`, `0.50`: `43.75%`, `1.00`: `13.02%`
- `E/I` Gain Sweep (26-ep `Grounded-FlyComp`): `0.35`: `17.71%`, `0.72`: `51.04%`, `1.05`: `57.29%`, `1.50`: `74.48%`, `2.20`: `76.04%`
- Learned Compartment Leak Means: Optic Lobe `0.758`, Central Complex `0.310`, Mushroom Body `0.075`, Descending Out `0.477`.
