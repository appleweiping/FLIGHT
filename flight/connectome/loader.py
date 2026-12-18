"""Empirical Drosophila connectome ingestion (FlyWire v783 + FlyVis optic lobe)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


NEUROTRANSMITTER_POLARITY: Dict[str, int] = {
    "acetylcholine": +1,   # Primary central excitatory neurotransmitter in Drosophila
    "gaba": -1,            # Primary fast ionotropic inhibitory neurotransmitter
    "glutamate": -1,       # Predominantly GluCl-mediated inhibitory/shunting in central fly brain
    "dopamine": 0,         # Neuromodulatory (three-factor eligibility gating in MB/CX)
    "octopamine": 0,       # Neuromodulatory arousal/reward signal
    "serotonin": 0,        # Neuromodulatory state gain control
}

NEUROTRANSMITTER_IS_GLUT: Dict[str, bool] = {
    "glutamate": True,
}


@dataclass
class OpticLobeConnectome:
    """Empirical 65-cell-type retinotopic Drosophila optic lobe (Lappalainen et al., 2024)."""

    cell_types: List[str]
    synapse_matrix: np.ndarray          # [N_ol, N_ol] postsynaptic <- presynaptic total synapses
    polarity_vector: np.ndarray         # [N_ol] presynaptic sign (+1 or -1)
    edge_sign_matrix: np.ndarray        # [N_ol, N_ol] literature-verified edge polarity
    center_matrix: np.ndarray           # [N_ol, N_ol] (0,0) column synapses
    surround_matrix: np.ndarray         # [N_ol, N_ol] lateral offset (|du|+|dv|>0) synapses
    photoreceptor_indices: np.ndarray   # R1..R8
    lamina_on_indices: np.ndarray       # L1, L5, Mi1, Tm3, T4a..T4d
    lamina_off_indices: np.ndarray      # L2, L3, L4, Tm1, Tm2, Tm4, Tm9, T5a..T5d
    output_projection_indices: np.ndarray


@dataclass
class WholeBrainFlyWireConnectome:
    """Compiled empirical FlyWire v783 cell-type super-graph & whole-brain statistics."""

    node_names: List[str]               # Annotated FlyWire cell-type / population IDs
    super_classes: List[str]            # optic, visual_projection, central, mushroom_body, central_complex, descending, etc.
    compartment_ids: np.ndarray         # 0=Optic/Sensory, 1=CentralComplex/Central, 2=MushroomBody, 3=Output/Descending
    neurotransmitters: List[str]        # Dominant empirical top_nt per population
    dale_signs: np.ndarray              # +1 (ACh), -1 (GABA/Glut)
    is_glutamatergic: np.ndarray        # Boolean mask for divisive shunting inhibition
    is_dopaminergic: np.ndarray         # Boolean mask for PAM/PPL1 DAN neuromodulators
    neuron_counts: np.ndarray           # Number of proofread FlyWire neurons per node
    synapse_adj: np.ndarray             # [N, N] postsynaptic_i <- presynaptic_j empirical synapse counts
    binary_adj: np.ndarray              # [N, N] directed binary support mask
    whole_brain_stats: Dict[str, object]


def load_flyvis_optic_lobe(json_path: Path) -> OpticLobeConnectome:
    """Parse TuragaLab/flyvis empirical fib25-fib19_v2.2.json optic lobe connectome."""
    with open(json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    cell_types = [node["name"] for node in raw["nodes"]]
    name_to_idx = {name: i for i, name in enumerate(cell_types)}
    n = len(cell_types)

    syn_mat = np.zeros((n, n), dtype=np.float32)
    sign_mat = np.zeros((n, n), dtype=np.float32)
    center_mat = np.zeros((n, n), dtype=np.float32)
    surround_mat = np.zeros((n, n), dtype=np.float32)

    sign_votes = np.zeros(n, dtype=np.float32)

    for edge in raw["edges"]:
        src = name_to_idx[edge["src"]]
        tar = name_to_idx[edge["tar"]]
        alpha = float(edge.get("alpha", 1.0))
        c_syn = 0.0
        s_syn = 0.0
        for offset_pair, count in edge.get("offsets", []):
            du, dv = offset_pair
            if du == 0 and dv == 0:
                c_syn += float(count)
            else:
                s_syn += float(count)
        tot = c_syn + s_syn
        if tot > 0:
            syn_mat[tar, src] += tot
            center_mat[tar, src] += c_syn
            surround_mat[tar, src] += s_syn
            sign_mat[tar, src] = np.sign(alpha) if alpha != 0 else 1.0
            sign_votes[src] += alpha * tot

    polarity_vec = np.where(sign_votes >= 0, 1.0, -1.0).astype(np.float32)
    # Photoreceptors R1-R8 are histaminergic inhibitory onto lamina monopolar cells (Hardie 1989)
    for i, name in enumerate(cell_types):
        if name.startswith("R") and name[1:].isdigit():
            polarity_vec[i] = -1.0

    photo_idx = np.array([i for i, c in enumerate(cell_types) if c in {f"R{k}" for k in range(1, 9)}], dtype=np.int64)
    on_set = {"L1", "L5", "Mi1", "Mi4", "Mi9", "Tm3", "T4a", "T4b", "T4c", "T4d"}
    off_set = {"L2", "L3", "L4", "Tm1", "Tm2", "Tm4", "Tm9", "T5a", "T5b", "T5c", "T5d"}
    on_idx = np.array([i for i, c in enumerate(cell_types) if c in on_set], dtype=np.int64)
    off_idx = np.array([i for i, c in enumerate(cell_types) if c in off_set], dtype=np.int64)
    out_set = {"T4a", "T4b", "T4c", "T4d", "T5a", "T5b", "T5c", "T5d", "TmY3", "TmY4", "TmY5a", "TmY14", "TmY15", "TmY18"}
    out_idx = np.array([i for i, c in enumerate(cell_types) if c in out_set], dtype=np.int64)

    return OpticLobeConnectome(
        cell_types=cell_types,
        synapse_matrix=syn_mat,
        polarity_vector=polarity_vec,
        edge_sign_matrix=sign_mat,
        center_matrix=center_mat,
        surround_matrix=surround_mat,
        photoreceptor_indices=photo_idx,
        lamina_on_indices=on_idx,
        lamina_off_indices=off_idx,
        output_projection_indices=out_idx,
    )


def _classify_compartment(row: pd.Series) -> Tuple[int, str]:
    """Map real FlyWire annotations (super_class, cell_class, cell_sub_class, cell_type) to canonical subsystems.

    Returns (compartment_id, canonical_region):
      0 -> Optic Lobe & Visual/Sensory Afferents (fast retinotopic regime)
      1 -> Central Complex & Associative Central Brain (medium recurrent ring/attractor regime)
      2 -> Mushroom Body (KC, APL, MBON, PAM/PPL1 DANs - slow sparse expansion regime)
      3 -> Output / Descending / Premotor Efferents
    """
    sc = str(row.get("super_class", "") or "").lower()
    cc = str(row.get("cell_class", "") or "").lower()
    csc = str(row.get("cell_sub_class", "") or "").lower()
    ct = str(row.get("cell_type", "") or "")
    ct_low = ct.lower()

    # Mushroom Body circuit: Kenyon cells (KC*), MBON*, APL, DPM, PAM*, PPL1*
    if (
        "mushroom" in cc
        or "kenyon" in cc
        or "mbon" in cc
        or "dan" in cc
        or ct.startswith(("KC", "MBON", "APL", "DPM", "PAM", "PPL1"))
    ):
        return 2, "mushroom_body"

    # Central Complex circuit: CX, EPG, PEN, PEG, PFL, Delta7, FB*, EB*, PB*, NO*
    if (
        "central_complex" in cc
        or "cx" == cc
        or ct.startswith(("EPG", "PEN", "PEG", "PFL", "PFN", "Delta7", "FB", "ExR", "hDelta", "vDelta", "ER"))
    ):
        return 1, "central_complex"

    # Calyx Projection Neurons (ALPN -> Mushroom Body KC) & Somatotopic Ascending/Sensory/Visual Projection Afferents
    if cc == "alpn" or csc == "alpn":
        return 0, "alpn"
    if sc in {"ascending", "sensory_ascending"}:
        return 0, "ascending"
    if sc in {"optic", "sensory", "visual_projection", "visual_centrifugal"}:
        return 0, sc

    # Descending / Motor / Efferent
    if sc in {"descending", "motor", "endocrine"} or str(row.get("flow", "")).lower() == "efferent":
        return 3, sc if sc else "descending"

    # Remaining central brain / ascending / lateral horn / antennal lobe interneurons
    return 1, sc if sc else "central"


def compile_flywire_connectome(
    annotations_tsv: Path,
    connections_feather: Path,
    target_nodes: int = 384,
    min_edge_synapses: int = 5,
) -> WholeBrainFlyWireConnectome:
    """Compile empirical FlyWire v783 139,248-neuron annotations & proofread synapses into a structured connectome.

    Extracts exact whole-brain statistics from all 139,248 proofread neurons and ~54.5M synapses,
    and compiles a stratified N-population biological circuit graph preserving authentic
    Optic Lobe -> {Central Complex, Mushroom Body} -> Output connectivity and neurotransmitter Dale signs.
    """
    use_cols = [
        "root_id",
        "flow",
        "super_class",
        "cell_class",
        "cell_sub_class",
        "cell_type",
        "hemibrain_type",
        "top_nt",
        "top_nt_conf",
        "side",
    ]
    ann = pd.read_csv(annotations_tsv, sep="\t", usecols=use_cols, low_memory=False)
    ann["root_id"] = ann["root_id"].astype(np.int64)
    ann["top_nt"] = ann["top_nt"].fillna("acetylcholine").str.lower()
    ann["group_type"] = ann["cell_type"].fillna(ann["hemibrain_type"]).fillna(ann["cell_class"]).fillna(ann["super_class"]).fillna("unassigned")

    comp_info = ann.apply(_classify_compartment, axis=1)
    ann["compartment_id"] = [c[0] for c in comp_info]
    ann["canonical_region"] = [c[1] for c in comp_info]

    total_neurons = int(len(ann))
    nt_distribution = ann["top_nt"].value_counts().to_dict()
    superclass_distribution = ann["super_class"].fillna("unassigned").value_counts().to_dict()

    # Load empirical proofread synaptic connections from Zenodo 10676866 feather file
    import pyarrow.feather as pf
    avail_cols = set(pf.read_table(connections_feather, memory_map=True).schema.names)
    pre_col = "pre_pt_root_id" if "pre_pt_root_id" in avail_cols else "pre_root_id"
    post_col = "post_pt_root_id" if "post_pt_root_id" in avail_cols else "post_root_id"
    syn_col = "syn_count" if "syn_count" in avail_cols else "count"
    conn_df = pd.read_feather(connections_feather, columns=[pre_col, post_col, syn_col])

    # Aggregate across neuropils per directed neuron pair (pre -> post)
    total_synapses_raw = int(conn_df[syn_col].sum())
    total_neuropil_rows = int(len(conn_df))

    # Select stratified biological cell-type populations across all 4 functional compartments
    # ranked by proofread inter-compartment + total synaptic flux (preserving VPN, CX, bilateral MB, and DN tracts):
    # Compartment 0 (Sensory/VPN, 96): 52 visual_projection + 24 optic + 20 sensory
    # Compartment 1 (Associative/CX, 128): 48 central_complex + 64 central + 12 ascending + 4 sensory_ascending
    # Compartment 2 (Bilateral Mushroom Body, 96): KC, APL, DPM, MBON, PAM/PPL1 DAN
    # Compartment 3 (Descending / Motor Efferents, 64): high-flux descending & motor command populations
    side_s = ann["side"].fillna("C").astype(str).str[0]
    ann["pop_key"] = np.where(
        ann["compartment_id"] == 2,
        ann["canonical_region"].astype(str) + "::" + ann["group_type"].astype(str) + "_" + side_s,
        ann["canonical_region"].astype(str) + "::" + ann["group_type"].astype(str),
    )

    root_comp = pd.Series(ann["compartment_id"].values, index=ann["root_id"].values)
    root_pop = pd.Series(ann["pop_key"].values, index=ann["root_id"].values)
    pre_c_all = conn_df[pre_col].map(root_comp)
    post_c_all = conn_df[post_col].map(root_comp)
    valid_all = pre_c_all.notna() & post_c_all.notna()

    flux_df = pd.DataFrame({
        "pre_pop": conn_df.loc[valid_all, pre_col].map(root_pop),
        "post_pop": conn_df.loc[valid_all, post_col].map(root_pop),
        "pre_c": pre_c_all[valid_all].astype(np.int8),
        "post_c": post_c_all[valid_all].astype(np.int8),
        "syn": conn_df.loc[valid_all, syn_col].astype(np.int64),
    })
    cross_df = flux_df[flux_df["pre_c"] != flux_df["post_c"]]
    out_cross = cross_df.groupby("pre_pop")["syn"].sum()
    in_cross = cross_df.groupby("post_pop")["syn"].sum()
    tot_out = flux_df.groupby("pre_pop")["syn"].sum()
    tot_in = flux_df.groupby("post_pop")["syn"].sum()

    pop_summary = (
        ann.groupby(["compartment_id", "pop_key", "canonical_region"], as_index=False)
        .agg(
            neuron_count=("root_id", "count"),
            dominant_nt=("top_nt", lambda s: s.value_counts().index[0]),
        )
    )
    pop_summary["cross_flux"] = pop_summary["pop_key"].map(out_cross).fillna(0.0) + pop_summary["pop_key"].map(in_cross).fillna(0.0)
    pop_summary["tot_flux"] = pop_summary["pop_key"].map(tot_out).fillna(0.0) + pop_summary["pop_key"].map(tot_in).fillna(0.0)
    pop_summary["is_named"] = (
        ~pop_summary["pop_key"].str.contains("::unassigned")
        & ~pop_summary["pop_key"].str.endswith("::central")
    ).astype(int)
    pop_summary["flux_score"] = pop_summary["cross_flux"] + 0.25 * pop_summary["tot_flux"]

    scale = target_nodes / 384.0

    def _pick_region(comp_id: int, region: Optional[str], k: int) -> pd.DataFrame:
        kk = max(1, int(round(k * scale)))
        sub = pop_summary[pop_summary["compartment_id"] == comp_id]
        if region is not None:
            sub = sub[sub["canonical_region"] == region]
        return sub.sort_values(
            by=["is_named", "flux_score", "neuron_count", "pop_key"],
            ascending=[False, False, False, True],
        ).head(kk)

    selected_frames = [
        _pick_region(0, "alpn", 32),
        _pick_region(0, "ascending", 8),
        _pick_region(0, "sensory", 8),
        _pick_region(0, "visual_projection", 48),
        _pick_region(1, "central_complex", 56),
        _pick_region(1, "central", 72),
        _pick_region(2, None, 96),
        _pick_region(3, None, 64),
    ]

    selected_pops = pd.concat(selected_frames, ignore_index=True)
    selected_pops = selected_pops.sort_values(by=["compartment_id", "pop_key"]).reset_index(drop=True)
    selected_pops["node_idx"] = np.arange(len(selected_pops), dtype=np.int32)

    pop_to_idx = dict(zip(selected_pops["pop_key"], selected_pops["node_idx"]))
    ann_mapped = ann[ann["pop_key"].isin(pop_to_idx)].copy()
    ann_mapped["node_idx"] = ann_mapped["pop_key"].map(pop_to_idx).astype(np.int32)
    mapped_neurons = int(len(ann_mapped))

    valid_sel = flux_df["pre_pop"].isin(pop_to_idx) & flux_df["post_pop"].isin(pop_to_idx)
    sub_edges = pd.DataFrame({
        "pre": flux_df.loc[valid_sel, "pre_pop"].map(pop_to_idx).astype(np.int32),
        "post": flux_df.loc[valid_sel, "post_pop"].map(pop_to_idx).astype(np.int32),
        "syn": flux_df.loc[valid_sel, "syn"].astype(np.int64),
    })
    agg_edges = sub_edges.groupby(["post", "pre"], as_index=False)["syn"].sum()

    n_nodes = len(selected_pops)
    syn_adj = np.zeros((n_nodes, n_nodes), dtype=np.float32)
    syn_adj[agg_edges["post"].values, agg_edges["pre"].values] = agg_edges["syn"].values.astype(np.float32)

    # Apply biological minimum synapse threshold to remove single-synapse EM reconstruction noise
    syn_adj[syn_adj < float(min_edge_synapses)] = 0.0
    bin_adj = (syn_adj > 0).astype(np.float32)

    # Compute directed reciprocity on the compiled empirical connectome
    off_diag = 1.0 - np.eye(n_nodes, dtype=np.float32)
    dir_edges = bin_adj * off_diag
    n_dir_edges = float(dir_edges.sum())
    reciprocal_edges = float((dir_edges * dir_edges.T).sum())
    reciprocity = reciprocal_edges / max(n_dir_edges, 1.0)

    nts = selected_pops["dominant_nt"].tolist()
    dale_signs = np.array(
        [
            +1.0 if NEUROTRANSMITTER_POLARITY.get(nt, 1) >= 0 else -1.0
            for nt in nts
        ],
        dtype=np.float32,
    )
    is_glut = np.array([bool(NEUROTRANSMITTER_IS_GLUT.get(nt, False)) for nt in nts], dtype=bool)
    is_da = np.array([nt in {"dopamine", "octopamine", "serotonin"} for nt in nts], dtype=bool)

    whole_brain_stats = {
        "dataset": "FlyWire v783 (FAFB) + Eckstein2024 Neurotransmitters + Schlegel2024 Annotations",
        "zenodo_record": "10.5281/zenodo.10676866",
        "total_proofread_neurons": total_neurons,
        "total_synaptic_contacts": total_synapses_raw,
        "total_neuropil_edge_records": total_neuropil_rows,
        "neurotransmitter_neuron_counts": {str(k): int(v) for k, v in nt_distribution.items()},
        "superclass_neuron_counts": {str(k): int(v) for k, v in superclass_distribution.items()},
        "compiled_population_nodes": int(n_nodes),
        "compiled_mapped_neurons": mapped_neurons,
        "compiled_directed_edges": int(bin_adj.sum()),
        "compiled_synapses_represented": float(syn_adj.sum()),
        "compiled_edge_density": float(bin_adj.sum() / (n_nodes * n_nodes)),
        "compiled_reciprocity": float(reciprocity),
        "excitatory_ach_populations": int((dale_signs > 0).sum()),
        "inhibitory_gaba_glut_populations": int((dale_signs < 0).sum()),
        "glutamatergic_shunt_populations": int(is_glut.sum()),
        "neuromodulatory_dan_oan_populations": int(is_da.sum()),
    }

    return WholeBrainFlyWireConnectome(
        node_names=selected_pops["pop_key"].tolist(),
        super_classes=selected_pops["canonical_region"].tolist(),
        compartment_ids=selected_pops["compartment_id"].values.astype(np.int64),
        neurotransmitters=nts,
        dale_signs=dale_signs,
        is_glutamatergic=is_glut,
        is_dopaminergic=is_da,
        neuron_counts=selected_pops["neuron_count"].values.astype(np.int64),
        synapse_adj=syn_adj,
        binary_adj=bin_adj,
        whole_brain_stats=whole_brain_stats,
    )


def save_compiled_connectome(
    out_dir: Path,
    optic: OpticLobeConnectome,
    brain: WholeBrainFlyWireConnectome,
    rewired_ensemble: Optional[np.ndarray] = None,
    rewired_syn_ensemble: Optional[np.ndarray] = None,
) -> None:
    """Persist compact (<15MB) compiled empirical connectome tensors and provenance JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays = {
        "ol_synapse_matrix": optic.synapse_matrix,
        "ol_polarity_vector": optic.polarity_vector,
        "ol_edge_sign_matrix": optic.edge_sign_matrix,
        "ol_center_matrix": optic.center_matrix,
        "ol_surround_matrix": optic.surround_matrix,
        "ol_photo_idx": optic.photoreceptor_indices,
        "ol_on_idx": optic.lamina_on_indices,
        "ol_off_idx": optic.lamina_off_indices,
        "ol_out_idx": optic.output_projection_indices,
        "wb_compartment_ids": brain.compartment_ids,
        "wb_dale_signs": brain.dale_signs,
        "wb_is_glutamatergic": brain.is_glutamatergic,
        "wb_is_dopaminergic": brain.is_dopaminergic,
        "wb_neuron_counts": brain.neuron_counts,
        "wb_synapse_adj": brain.synapse_adj,
        "wb_binary_adj": brain.binary_adj,
    }
    if rewired_ensemble is not None:
        arrays["wb_degpres_rewires_20"] = rewired_ensemble.astype(np.uint8)
    if rewired_syn_ensemble is not None:
        arrays["wb_degpres_rewires_syn_20"] = rewired_syn_ensemble.astype(np.float32)

    np.savez_compressed(out_dir / "compiled_flywire_v783_flyvis.npz", **arrays)

    meta = {
        "optic_lobe_cell_types": optic.cell_types,
        "whole_brain_node_names": brain.node_names,
        "whole_brain_super_classes": brain.super_classes,
        "whole_brain_neurotransmitters": brain.neurotransmitters,
        "whole_brain_stats": brain.whole_brain_stats,
    }
    with open(out_dir / "connectome_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def load_compiled_connectome(
    connectome_dir: Path,
) -> Tuple[OpticLobeConnectome, WholeBrainFlyWireConnectome, Optional[np.ndarray], Optional[np.ndarray]]:
    """Load pre-compiled empirical connectome tensors, metadata, and 20-graph degree+weight rewires."""
    npz = np.load(connectome_dir / "compiled_flywire_v783_flyvis.npz")
    with open(connectome_dir / "connectome_metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    optic = OpticLobeConnectome(
        cell_types=meta["optic_lobe_cell_types"],
        synapse_matrix=npz["ol_synapse_matrix"].astype(np.float32),
        polarity_vector=npz["ol_polarity_vector"].astype(np.float32),
        edge_sign_matrix=npz["ol_edge_sign_matrix"].astype(np.float32),
        center_matrix=npz["ol_center_matrix"].astype(np.float32),
        surround_matrix=npz["ol_surround_matrix"].astype(np.float32),
        photoreceptor_indices=npz["ol_photo_idx"].astype(np.int64),
        lamina_on_indices=npz["ol_on_idx"].astype(np.int64),
        lamina_off_indices=npz["ol_off_idx"].astype(np.int64),
        output_projection_indices=npz["ol_out_idx"].astype(np.int64),
    )

    brain = WholeBrainFlyWireConnectome(
        node_names=meta["whole_brain_node_names"],
        super_classes=meta["whole_brain_super_classes"],
        compartment_ids=npz["wb_compartment_ids"].astype(np.int64),
        neurotransmitters=meta["whole_brain_neurotransmitters"],
        dale_signs=npz["wb_dale_signs"].astype(np.float32),
        is_glutamatergic=npz["wb_is_glutamatergic"].astype(bool),
        is_dopaminergic=npz["wb_is_dopaminergic"].astype(bool),
        neuron_counts=npz["wb_neuron_counts"].astype(np.int64),
        synapse_adj=npz["wb_synapse_adj"].astype(np.float32),
        binary_adj=npz["wb_binary_adj"].astype(np.float32),
        whole_brain_stats=meta["whole_brain_stats"],
    )
    rewires = npz["wb_degpres_rewires_20"].astype(np.float32) if "wb_degpres_rewires_20" in npz else None
    rewires_syn = npz["wb_degpres_rewires_syn_20"].astype(np.float32) if "wb_degpres_rewires_syn_20" in npz else rewires
    return optic, brain, rewires, rewires_syn
