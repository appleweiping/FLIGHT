---
type: claim
node_id: claim:c5-continual-dtep
name: "C5: Unconfounded Replay-Free Continual Consolidation via DTEP"
description: ""
node_type: claim
status: drafted
provenance: ".aris/traces/experiment-audit/2026-12-18_run01/"
tags: []
date: 2026-12-18
added: 2026-12-18T15:24:52Z
---

# C5: Unconfounded Replay-Free Continual Consolidation via DTEP

**status:** `drafted`

## Statement
Under identical post-Task-0 developmental backbone maturation on 5-task Split-CIFAR-10 (replay_buffer_size=0), FLIGHT (37.32% AIA, 15.82% Final, 40.79% Forgetting) beats symmetric FLIGHT_wo_DTEP (32.11%, 15.00%, 63.48%) and ResNet_Online_EWC (36.67%, 15.10%, 80.12%) on all three metrics.

## Honest scope
Evaluated on 5-task Split-CIFAR-10 (500 train / 200 test per class, 5 epochs/task, single-head 10-way inference).

## Evidence chain
results/e6_continual_splitcifar.json

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

