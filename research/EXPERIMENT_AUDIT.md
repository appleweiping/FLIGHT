# Experiment Audit Report

**Date**: 2026-12-18
**Auditor**: Independent zero-context read-only subagent (`agent_id: 88d7d241bbabc3e849ab50662bb20a43`, Round 2 following Round 1 `aa131cd78ede91d4ea8559d8e70d90b9` remediation)
**Project**: `FLIGHT` (*FLy-Connectome Inhibition-Gated Heterogeneous Timescale Networks*)

## Overall Verdict: WARN (Checks A, B, C, D, F = PASS; Check E = WARN — Scope Qualifiers Recorded for Manuscripts)

## Integrity Status: warn

## Checks

### A. Ground Truth Provenance: PASS
- Zero model-derived ground truth across all 8 benchmark suites (`E1`–`E8`).
- `E1`, `E2`, `E4 (sCIFAR-10)`, `E6`, `E8B`, `E8C` load official `torchvision.datasets.CIFAR10` human labels (`flight/benchmarks/vision_ood.py:207-235`, `continual.py:34-79`).
- `E3` loads official `MedMNIST v2` (`PathMNIST` 7,180 test, `PneumoniaMNIST` 624 test) clinical ground-truth labels (`flight/benchmarks/biomedical.py:21-70`).
- `E4 (psMNIST)` loads official `torchvision.datasets.MNIST` labels (`flight/benchmarks/temporal_stream.py:80-128`).
- `E5` uses exact arithmetic sums `a + b` with asserted commuted-pair split disjointness (`Bounded-Addition`, `grounded_reasoning.py:91-99`) and deterministic rule-rendered token sequences with strict unordered channel-pair disjointness and causal teacher-forcing masks (`Grounded-FlyComp`, `grounded_reasoning.py:214-272, 368-373`).
- Procedural `CIFAR-10-C` (`vision_ood.py:36-182`) and 49-step 16-px chunked `psMNIST` (`temporal_stream.py:5, 115`) are explicitly disclosed.

### B. Score Normalization: PASS
- Zero metrics divide by prediction max/min/mean statistics (`flight/analysis/metrics.py:18-175`).
- In `E2`, raw `clean_acc`, `mean_corrupt_acc`, and `raw_uce` are reported side-by-side alongside relative `retention_ratio_pct` and `ResNet_Compact`-anchored `normalized_mce_vs_resnet` (`results/e2_ood_cifar10c.json:22-77`).
- All `100%` / `1.0` entries verified legitimate (`ResNet_Compact` GRU and `DeiT_Compact` causal Transformer external upper-bound baselines on `Grounded-FlyComp`; `CKA(X_i, X_i) = 1.0` diagonal identity; `1.0` contractive identity norm at `t=0` for unsigned homogeneous matrix).

### C. Result File Existence: PASS
- All 9 JSON artifacts exist in `results/`, backed by `427` atomic per-(suite, method, seed) cache files in `results/.cache/`.
- Programmatic verification of all ~550 reported values across `research/EXPERIMENT_LOG.md` and `research/NARRATIVE_REPORT.md` confirmed **0 numerical mismatches**.
- Global tracker status and all 9 suite rows are `DONE`.

### D. Dead Code Detection: PASS
- All 6 functions in `flight/analysis/metrics.py`, all 15 corruptions in `CORRUPTION_REGISTRY`, and all benchmark evaluators are called in `scripts/run_all_experiments.py`, unit-tested in `tests/test_flight.py`, and persisted into `results/*.json`.

### E. Scope Assessment: WARN
- Narrative avoids hype adjectives and explicitly states sample budgets (`5,000`-train low-data splits) and mesoscale `384`-population compilation (`23,343 / 139,248` FlyWire v783 proofread neurons, `6.62%` edge density).
- Scope qualifiers required in all three 2027 manuscripts (and Appendix boundary analysis):
  1. Disentangle component roles accurately (`E7` shows `HMTD` heterogeneous timescales and `APL k-WTA` drive delayed sequence memory on `Grounded-FlyComp`, whereas `DSCC` Dale polarity + shunting breaks sign-gauge symmetry, regularizes clean vision `+2.70 pp`, and provides neurotransmitter identifiability while `wo_Dale_Polarity` reaches `83.16%` in unconstrained $\mathbb{R}^{|E|}$).
  2. Report both the single-seed (`seed=42`) 21-graph paired shift (`20/21` [`-20.03 pp`] → `6/21` [`+26.51 pp`, $\hat{r}_{20}=0.2857$]) and 3-seed cross-seed variance (`63.02% ± 28.36%`) on `Grounded-FlyComp`.
  3. Explicitly note `FLIGHT`'s biological `FlyVis` retinotopic stem + `VPN -> LH` pathway (`E1/E2`) and L1/L2 + T4/T5 temporal-contrast encoder (`E4`) when comparing against central-only connectome baselines, using stem/parameter-matched `FLIGHT_DegPres_Rewire` and `FLIGHT_SignShuffle_Null` for strict topological/polarity isolation.
  4. State clearly in `E6` which configurations use post-Task-0 developmental backbone maturation (`FLIGHT`, `FLIGHT_wo_DTEP`, `FLIGHT_wo_APL_kWTA`) vs. unfrozen updates (`FLIGHT_Unfrozen_Naive`, `ResNet_Online_EWC`) and note intermediate-task plasticity limits without replay in the Appendix.
  5. State clearly in `E8A` that spectral/transient gain is evaluated on the compiled `DSCC` prior conductance operator at initialization (`init_seed=42`, margin-normalized Jacobian), and `E8B`–`E8E` evaluate the trained `seed=42` checkpoint (`3` random dropout masks per rate in `E8C`).

### F. Evaluation Type: real_gt (with explicit `self_supervised_proxy` and `real_gt_and_deterministic_simulation` tags)
- **PASS**: `E1`, `E2`, `E3`, `E4`, `E6` = `real_gt`; `Structural` = `self_supervised_proxy`; `E5` = `real_gt_and_deterministic_simulation`; `E7` = `real_gt` + deterministic simulation (`Grounded-FlyComp`); `E8` = `mixed_real_gt_and_structural_diagnostics`. Zero `synthetic_proxy` (model-derived GT) evaluations exist.

## Action Items for Paper Drafting (Step 7)
- Incorporate all 5 Check-E scope qualifiers verbatim into the Method, Experiments, and Appendix Limitations sections of the ICML 2027, ICCV 2027, and NeurIPS 2027 manuscripts so zero scope overclaims occur.

## Claim Impact
- Claim C1 (`E5` Topological Null Reversal): `needs_qualifier` (scope to `seed=42` 21-graph paired shift `20/21` → `6/21` + 3-seed mean vs. degree-preserving/sign-shuffled nulls; attribute sequence memory primarily to `HMTD` + `APL k-WTA`)
- Claim C2 (`E1/E2` Mesoscale Vision & Procedural OOD): `needs_qualifier` (distinguish stem-equipped `FLIGHT` vs. central-only connectome baselines and stem-matched `DegPres`/`SignShuffle` nulls)
- Claim C3 (`E3` MedMNIST v2 Clinical Generalization): `supported`
- Claim C4 (`E4/E5` Sequential Visual Streams & Addition): `needs_qualifier` (note L1/L2+T4/T5 opponent encoder in `E4` and parity with nulls on short-horizon `Bounded-Addition`)
- Claim C5 (`E6` Replay-Free Continual Consolidation): `needs_qualifier` (specify developmental freeze schedule and intermediate-task stability–plasticity trade-off)
- Claim C6 (`E7/E8` Ablations, Prior Spectrum, & Double Dissociation): `needs_qualifier` (specify compiled prior Jacobian at `init_seed=42` in `E8A` and single trained checkpoint `seed=42` in `E8B–E8E`)
