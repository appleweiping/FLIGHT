---
type: experiment
node_id: exp:exp-e1-e2
title: "E1 & E2: CIFAR-10 Clean, Label Efficiency & 75-Condition Procedural CIFAR-10-C OOD"
idea_id: "idea:idea-flight-connectome"
verdict: yes
confidence: high
date: "2026-12-18"
hardware: "4-vCPU Linux VM (PyTorch 2.x deterministic CPU)"
duration: ""
provenance: "results/e1_vision_cifar10.json, results/e2_ood_cifar10c.json"
added: 2026-12-18T15:24:50Z
tags: []
---

# E1 & E2: CIFAR-10 Clean, Label Efficiency & 75-Condition Procedural CIFAR-10-C OOD

**verdict:** `yes`  ·  **confidence:** `high`  ·  tests `idea:idea-flight-connectome`

## Metrics
FLIGHT 53.93% ± 2.21% Clean, 37.72% ± 0.69% OOD (70.00% retention), 65.05% active populations vs 70.25% DegPres rewire.

## Reasoning
Outperforms central-connectome baselines (ConnectomeX 41.17%/27.49%, MaleCNS 44.33%/28.85%, FlyGM 44.77%/29.79%) and degree-preserving/sign-shuffled nulls.

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

