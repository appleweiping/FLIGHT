---
type: claim
node_id: claim:c3-clinical-medmnist
name: "C3: Top-1 Overall PathMNIST & Top-1 AUROC PneumoniaMNIST Generalization"
description: ""
node_type: claim
status: drafted
provenance: ".aris/traces/experiment-audit/2026-12-18_run01/"
tags: []
date: 2026-12-18
added: 2026-12-18T15:24:52Z
---

# C3: Top-1 Overall PathMNIST & Top-1 AUROC PneumoniaMNIST Generalization

**status:** `drafted`

## Statement
FLIGHT ranks #1/9 across evaluated baselines on PathMNIST (82.36% Acc, 76.52% F1, 97.41% AUROC) and #1/9 on PneumoniaMNIST Macro-AUROC (95.75%).

## Honest scope
PathMNIST uses 5,000 train / 7,180 official test (8 epochs); PneumoniaMNIST 0.5-threshold Top-1 Acc is 82.21% vs DeiT_Compact 85.79%.

## Evidence chain
results/e3_biomedical_medmnist.json

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

