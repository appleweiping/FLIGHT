---
type: experiment
node_id: exp:exp-e3
title: "E3: MedMNIST v2 Clinical Cross-Domain Generalization"
idea_id: "idea:idea-flight-connectome"
verdict: yes
confidence: high
date: "2026-12-18"
hardware: "4-vCPU Linux VM (PyTorch 2.x deterministic CPU)"
duration: ""
provenance: "results/e3_biomedical_medmnist.json"
added: 2026-12-18T15:24:50Z
tags: []
---

# E3: MedMNIST v2 Clinical Cross-Domain Generalization

**verdict:** `yes`  ·  **confidence:** `high`  ·  tests `idea:idea-flight-connectome`

## Metrics
PathMNIST #1/9 overall: 82.36% Acc, 76.52% F1, 97.41% AUROC; PneumoniaMNIST #1/9 AUROC: 95.75% (82.21% 0.5-thresh Acc).

## Reasoning
Ranks #1 across all 9 evaluated architectures on PathMNIST Acc/F1/AUROC and PneumoniaMNIST AUROC.

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

