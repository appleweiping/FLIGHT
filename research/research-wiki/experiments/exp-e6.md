---
type: experiment
node_id: exp:exp-e6
title: "E6: 5-Task Replay-Free Split-CIFAR-10 Continual Consolidation"
idea_id: "idea:idea-flight-connectome"
verdict: yes
confidence: high
date: "2026-12-18"
hardware: "4-vCPU Linux VM (PyTorch 2.x deterministic CPU)"
duration: ""
provenance: "results/e6_continual_splitcifar.json"
added: 2026-12-18T15:24:51Z
tags: []
---

# E6: 5-Task Replay-Free Split-CIFAR-10 Continual Consolidation

**verdict:** `yes`  ·  **confidence:** `high`  ·  tests `idea:idea-flight-connectome`

## Metrics
FLIGHT 37.32% AIA, 15.82% Final Acc, 40.79% Forgetting vs symmetric FLIGHT_wo_DTEP (32.11% AIA, 15.00% Final, 63.48% Forgetting) and ResNet_Online_EWC (36.67%, 15.10%, 80.12%).

## Reasoning
Unconfounded symmetric post-Task-0 developmental protocol shows DTEP improves AIA, Final Acc, and Forgetting simultaneously.

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

