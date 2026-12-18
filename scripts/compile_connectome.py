#!/usr/bin/env python3
"""Compile empirical FlyWire v783 (139,248 proofread neurons) + FlyVis optic lobe + 20-graph null ensemble."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flight.connectome.loader import (
    compile_flywire_connectome,
    load_flyvis_optic_lobe,
    save_compiled_connectome,
)
from flight.connectome.null_models import (
    compute_structural_diagnostics,
    erdos_renyi_directed_null,
    generate_degree_preserving_ensemble,
)


def main() -> None:
    t0 = time.time()
    raw_dir = ROOT / "data" / "raw_connectome"
    out_dir = ROOT / "data" / "connectome"
    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    print("[1/4] Parsing empirical FlyVis 65-cell-type retinotopic optic lobe...")
    optic = load_flyvis_optic_lobe(raw_dir / "flyvis_fib25_fib19_v2.2.json")
    print(f"      FlyVis cell types: {len(optic.cell_types)}, total center+surround synapses: {optic.synapse_matrix.sum():.0f}")

    print("[2/4] Compiling empirical FlyWire v783 139,255-neuron whole-brain connectome...")
    brain = compile_flywire_connectome(
        annotations_tsv=raw_dir / "flywire_neuron_annotations.tsv",
        connections_feather=raw_dir / "proofread_connections_783.feather",
        target_nodes=384,
        min_edge_synapses=5,
    )
    print("      Whole-brain summary:", json.dumps(brain.whole_brain_stats, indent=2))

    print("[3/4] Generating 20-graph Maslov-Sneppen directed degree- & weight-preserving rewired ensemble...")
    rewires_20, rewires_syn_20, swap_stats = generate_degree_preserving_ensemble(
        brain.binary_adj,
        synapse_adj=brain.synapse_adj,
        num_graphs=20,
        swaps_per_edge=8,
        base_seed=2027,
    )
    mean_overlap = float(np.mean([s["edge_overlap_fraction"] for s in swap_stats]))
    print(f"      Generated 20 rewires; mean residual edge overlap = {mean_overlap * 100:.2f}%")

    print("[4/4] Computing structural graph diagnostics (Anatomical vs. 20 Rewires vs. ER Null)...")
    anat_diag = compute_structural_diagnostics(brain.binary_adj, brain.compartment_ids)
    rewire_diags = [compute_structural_diagnostics(rewires_20[k], brain.compartment_ids) for k in range(20)]
    er_adj, _ = erdos_renyi_directed_null(brain.binary_adj, synapse_adj=brain.synapse_adj, seed=101)
    er_diag = compute_structural_diagnostics(er_adj, brain.compartment_ids)

    rewire_summary = {}
    for key in anat_diag:
        vals = [d[key] for d in rewire_diags]
        rewire_summary[key] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }

    save_compiled_connectome(
        out_dir,
        optic,
        brain,
        rewired_ensemble=rewires_20,
        rewired_syn_ensemble=rewires_syn_20,
    )

    diag_payload = {
        "compile_wall_seconds": round(time.time() - t0, 2),
        "flyvis_optic_lobe": {
            "num_cell_types": len(optic.cell_types),
            "total_column_synapses": float(optic.synapse_matrix.sum()),
            "center_synapses": float(optic.center_matrix.sum()),
            "surround_synapses": float(optic.surround_matrix.sum()),
            "on_channel_types": [optic.cell_types[i] for i in optic.lamina_on_indices],
            "off_channel_types": [optic.cell_types[i] for i in optic.lamina_off_indices],
            "output_projection_types": [optic.cell_types[i] for i in optic.output_projection_indices],
        },
        "flywire_whole_brain": brain.whole_brain_stats,
        "rewiring_swap_statistics": {
            "num_rewired_graphs": 20,
            "swaps_per_edge": 8,
            "mean_edge_overlap_fraction": mean_overlap,
            "min_edge_overlap_fraction": float(np.min([s["edge_overlap_fraction"] for s in swap_stats])),
            "max_edge_overlap_fraction": float(np.max([s["edge_overlap_fraction"] for s in swap_stats])),
        },
        "structural_comparison": {
            "anatomical": anat_diag,
            "degree_preserving_20_ensemble": rewire_summary,
            "erdos_renyi_null": er_diag,
        },
    }
    with open(res_dir / "connectome_structural_diagnostics.json", "w", encoding="utf-8") as f:
        json.dump(diag_payload, f, indent=2)

    print(f"[DONE] Saved compiled connectome to {out_dir} and diagnostics to {res_dir / 'connectome_structural_diagnostics.json'}")


if __name__ == "__main__":
    main()
