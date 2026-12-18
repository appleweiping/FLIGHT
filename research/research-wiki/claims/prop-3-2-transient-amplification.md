---
type: claim
node_id: claim:prop-3-2-transient-amplification
name: "Proposition 3.2: Numerical-Abscissa Lower Bound on Non-Normal E/I Transient Energy Gain"
description: ""
node_type: claim
status: drafted
provenance: ".aris/traces/experiment-audit/2026-12-18_run01/"
tags: []
date: 2026-12-18
added: 2026-12-18T15:24:51Z
---

# Proposition 3.2: Numerical-Abscissa Lower Bound on Non-Normal E/I Transient Energy Gain

**status:** `drafted`

## Statement
For linearized compartmental Jacobian J = -diag(alpha) + diag(alpha) W_eff with numerical abscissa omega(J) > 0, maximum transient energy gain satisfies sup_{t>=0} ||exp(tJ)||_2^2 >= 1 + 2 omega(J) t + O(t^2) > 1 even when asymptotically damped.

## Honest scope
Applies to linearized non-normal E/I dynamics; Dale+homogeneous leaks can exhibit higher raw transient gain (7.130x) than Dale+heterogeneous (5.504x) while lacking slow working-memory retention.

## Evidence chain
flight/connectome/compiler.py, results/e8_theory_lesions_diagnostics.json

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

