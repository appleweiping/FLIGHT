# FINAL_PROPOSAL & Top-Conference Self-Audit Specification: FLIGHT

**Project Acronym**: `FLIGHT` (**FL**y-Connectome **I**nhibition-**G**ated **H**eterogeneous **T**imescale Networks)
**Target Submissions**: ICML 2027 (Main Track), ICCV 2027 (Main Track), NeurIPS 2027 (Main Track)

---

## 1. Explicit Answers to Top-Conference Design Questions (Pre-Execution Mandate)

Before writing a single line of model code, we establish the exact bar required to surpass 2026 competitors (`ConnectomeX` `arXiv:2610.08418`, `Cho et al. MaleCNS` `arXiv:2610.10014`, `FlyGM` `arXiv:2602.17997`, `FlyCNS` `arXiv:2609.28816`, and `Dhiman` `arXiv:2604.04033`):

1. **How many Benchmarks & What Quality? -> `6` High-Signal Benchmarks across 4 Orthogonal Regimes (all `real_gt` / deterministic rigorous splits)**:
   - **B1. Natural Visual Recognition & Label Efficiency (`CIFAR-10` @ 10%, 25%, 50%, 100% training labels)**: Direct benchmark parity with `ConnectomeX / FlyVision (Oct 2026)` plus few-shot sample-efficiency scaling.
   - **B2. Out-of-Distribution Sensory Corruption Suite (`CIFAR-10-C`, Hendrycks & Dietterich, 15 Corruption Types $\times$ 5 Severity Levels = 75 OOD Test Conditions)**: Evaluates real-world sensory degradation (noise, blur, weather, digital).
   - **B3. Cross-Domain Biomedical Visual Generalization (`PathMNIST` / `DermaMNIST` / `PneumoniaMNIST` from `MedMNIST v2`)**: Clinical histopathology, dermoscopy, and chest radiography with real patient diagnostic labels.
   - **B4. Long-Horizon Sequential Visual Stream (`sCIFAR-10` Row-Stream & `psMNIST` Permuted Sequential Stream)**: Tests multi-timescale recurrent working memory over 32-step and 196-step temporal horizons.
   - **B5. Grounded Relational Composition & Carry-Stratified Algorithmic Reasoning (`Grounded-FlyComp` + `Bounded-Addition` $a+b \le 100$)**: Direct head-to-head protocol matching **KAIST Cho et al. (`arXiv:2610.10014`, Oct 2026)** — unseen commuted operand pairs with carry stratification AND 4-inequality strict paired scene-reversal & counterfactual attribute grounding!
   - **B6. Replay-Free Class-Incremental Continual Learning (`5-Task Split-CIFAR-10`, 0 Exemplar Replay Buffer)**: Tests catastrophic forgetting resistance across 5 sequential 2-class tasks without storing past data.

2. **How many External Baselines & Topological Nulls? -> `8` External Top-Conference/2026 Frameworks + `3` Strict Topological Null Models (`11` Comparison Baselines)**:
   - *2024–2026 Connectome-Constrained Competitors*:
     1. `FlyVis-DMN` (Lappalainen et al., *Nature* 2024)
     2. `ConnectomeX` / `FlyVision` (Li et al., *arXiv:2610.08418*, Oct 2026)
     3. `MaleCNS-Unsigned-RNN` (Cho, Kang & Kim, *arXiv:2610.10014*, Oct 2026)
     4. `FlyGM-GNN` (Jin et al., *arXiv:2602.17997*, Jun 2026)
   - *External Top-Conference Bio-Inspired & Mainstream Deep Baselines (Parameter-Matched)*:
     5. `CfC-Liquid` (Closed-form Continuous-Time Liquid Neural Network; Hasani et al., *Nat. Mach. Intell.* 2022)
     6. `LIF-SNN` (Surrogate-Gradient Leaky Integrate-and-Fire Spiking Network; Neftci et al. 2019 / Fang et al. *NeurIPS* 2021)
     7. `BioESN` (Spectral-Normalized Sparse Reservoir / Echo-State Network; Morra et al., *Nat. Comput.* 2025)
     8. `ResNet-Compact` & `DeiT-Compact` (Parameter-matched ConvNet & Vision Transformer references; He et al. *CVPR* 2016; Dosovitskiy et al. *ICLR* 2021)
   - *Strict Causal Topological Null Controls (Answering Dhiman `arXiv:2604.04033`)*:
     9. `ER-Null` (Density-matched Erdős–Rényi random directed graph)
     10. `DegPres-Rewire-20` (20-graph Maslov–Sneppen directed in/out-degree-preserving rewired ensemble under shared random initialization!)
     11. `SignShuffle-Null` (Exact FlyWire v783 edges preserved, empirical ACh/GABA/Glut neurotransmitter signs randomly permuted)

3. **How many Core Architectural Components & What Quality? -> `3` Mathematically Coupled Modules + `2` Formal Theoretical Propositions**:
   - **Component 1: `DSCC` (Dale-Signed Synaptic Conductance Compiler)** — Compiles empirical FlyWire v783 + FlyVis synapse counts $C_{ij}$ and neurotransmitter predictions $\nu_j \in \{\text{ACh}, \text{GABA}, \text{Glut}\}$ into sign-definite excitatory and divisive/subtractive inhibitory conductances:
     $$\mathbf{W}_{\text{eff}} = \mathbf{D}_{\text{in}}^{-1/2} \left( \mathbf{M}_E \odot \mathrm{softplus}(\boldsymbol{\Theta}_E) - \gamma_{EI}\, \mathbf{M}_I \odot \mathrm{softplus}(\boldsymbol{\Theta}_I) \right), \quad \mathbf{G}_{\text{shunt}}(\mathbf{h}) = \frac{1}{1 + \beta_s \mathbf{M}_{\text{Glut}} \mathrm{ReLU}(\mathbf{h})}$$
     accompanied by **Proposition 3.1 (Dale-Balanced Jacobian Spectral Bound)** and **Proposition 3.2 (Non-Normal Transient Amplification Collapse under Degree-Preserving Rewiring or Sign Permutation)**.
   - **Component 2: `HMTD` (Heterogeneous Multi-Timescale Neuropil Dynamics)** — Maps real FlyWire superclasses/neuropils to compartmentalized continuous-time leaky integrators across Optic Lobe ($\tau_i \in [2, 10]\text{ ms}$, parallel ON/OFF edge-motion pathways), Central Complex ($\tau_i \in [15, 60]\text{ ms}$, recurrent ring-attractor integration), and Mushroom Body ($\tau_i \in [80, 300]\text{ ms}$, Kenyon-Cell sparse $k$-WTA expansion via global GABAergic APL feedback inhibition).
   - **Component 3: `DTEP` (Dopaminergic Three-Factor Eligibility Plasticity)** — Models PAM/PPL1 dopaminergic neuromodulation over KC$\to$MBON compartments via local pre-post synaptic eligibility traces $\mathbf{E}_{t+1} = \lambda_e \mathbf{E}_t + \phi_{\text{post}}(\mathbf{h}_t^{\text{MBON}}) \psi_{\text{pre}}(\mathbf{z}_t^{\text{KC}})^\top$ gated by prediction-entropy/surprise neuromodulatory signal $\delta_{\text{DA}}(t)$ with synaptic consolidation protection for replay-free continual learning and test-time OOD calibration.

4. **How many Evaluation Metrics? -> `10` Rigorous Quantitative Metrics**:
   - `Top-1 Acc (%)`, `Macro-AUROC (%)`, `mCE` ($\downarrow$, normalized mean corruption error), `rAcc (%)` ($\uparrow$, corruption retention ratio), `Strict 4-Inequality Paired Grounding Score (%)` (chance $= 16.67\%$), `Counterfactual Attribute Sensitivity (%)`, `Carry-Stratified Exact Addition Acc (%)`, `Continual AIA (%)` & `Backward Transfer / Forgetting BWT (%)`, `Finite-Ensemble Topological Rank` $\hat{r}_{20} \in [1/21, 1]$ with 95% Bootstrap CI, and `Active Synaptic Operations (SOPs / Sparsity %)` + `CKA Representational Similarity`.

5. **Beyond Main Comparisons & Ablations — `7` Deep-Dive Analytical Experiments**:
   1. **Dhiman-Protocol 21-Graph Topological Ensemble & Sign-Shuffle Dissection** (proving why unsigned connectomes collapse under shared init while `FLIGHT` ranks $1/21$).
   2. **Virtual Neurogenetics & In-Silico Neuropil Lesion Suite** (silencing GABAergic APL neuron, ablating Kenyon Cells, silencing PAM/PPL1 Dopaminergic feedback, lesioning Central Complex ring recurrence).
   3. **Acute Neuron-Loss & Synaptic-Noise Fault-Tolerance Curves** (0% $\to$ 60% random post-training neuron dropout).
   4. **Label-Efficiency Scaling Curve** (10%, 25%, 50%, 100% training data).
   5. **Biophysical Hyperparameter Sensitivity Surfaces** (E/I ratio $\gamma_{EI}$, Kenyon-Cell $k$-WTA sparsity $k\%$, multi-timescale dispersion $\tau_{\max}/\tau_{\min}$).
   6. **Jacobian Spectrum & Henrici Non-Normality Empirical Verification** (directly validating Propositions 3.1 & 3.2 on the compiled FlyWire v783 matrix).
   7. **Emergent Neuropil Functional Specialization & CKA Geometry + Boundary Failure Analysis** (Optic Lobe vs. Central Complex vs. Mushroom Body selectivity heatmaps; failure cases and compute trade-offs documented transparently in Appendix).
