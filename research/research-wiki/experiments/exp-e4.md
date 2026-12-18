---
type: experiment
node_id: exp:exp-e4
title: "E4: Chunked Sequential Visual Streams (32-step sCIFAR-10 & 49-step psMNIST)"
idea_id: "idea:idea-flight-connectome"
verdict: yes
confidence: high
date: "2026-12-18"
hardware: "4-vCPU Linux VM (PyTorch 2.x deterministic CPU)"
duration: ""
provenance: "results/e4_temporal_stream.json"
added: 2026-12-18T15:24:50Z
tags: []
---

# E4: Chunked Sequential Visual Streams (32-step sCIFAR-10 & 49-step psMNIST)

**verdict:** `yes`  ·  **confidence:** `high`  ·  tests `idea:idea-flight-connectome`

## Metrics
psMNIST (49-step): 86.47% ± 0.23% (#1 connectome model); sCIFAR-10 (32-step): 37.93% ± 1.27% (#2 connectome model).

## Reasoning
Outperforms homogeneous MaleCNS_Unsigned_RNN (+5.99 pp on psMNIST, +1.05 pp on sCIFAR-10) and ConnectomeX (+3.34 pp, +3.07 pp).

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

