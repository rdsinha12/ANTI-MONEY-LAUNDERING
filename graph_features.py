"""The six graph-feature families (proposal section 7.5).

Account-level descriptors computed on one training-partition graph:

==================  ==========================================================
Degree              |N_in U N_out|  - distinct counterpart accounts
InDegree            |N_in|          - distinct accounts the node receives from
OutDegree           |N_out|         - distinct accounts the node transfers to
TxnFrequency        raw transaction records involving the node (multigraph)
PageRank            weighted by cumulative amount w_ij; damping 0.85,
                    tolerance 1e-6, max 100 iterations, uniform teleport and
                    uniform redistribution of dangling mass
Betweenness         weighted, directed, pivot-sampled Brandes (k source
                    pivots, fixed seed) on distances d_ij = 1 / (w_ij + eps)
==================  ==========================================================

Each transaction row receives the descriptors of both endpoints (``Sender_*``,
``Beneficiary_*``): 12 graph-feature columns, plus graph-history indicators.
Accounts absent from the fold's graph receive zeros and indicator 0.

The PageRank and betweenness implementations reproduce NetworkX's algorithms
(``networkx.pagerank`` / ``networkx.betweenness_centrality``) with SciPy and
Numba so that 1,000-pivot betweenness on ~515k nodes is tractable; the test
suite verifies numerical agreement with NetworkX.
"""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp

from aml_pipeline.config import GRAPH_FAMILIES, Config
from aml_pipeline.graph_construction import TransactionGraph, build_transaction_graph, edge_distance, to_networkx
from aml_pipeline.reproducibility import (
    atomic_write_json,
    atomic_write_parquet,
    fingerprint,
    get_logger,
    load_if_valid,
    package_versions,
    utc_now,
)

log = get_logger("graph_features")

#: family -> account-level column name
FAMILY_COLUMNS = {
    "degree": "Degree",
    "in_degree": "InDegree",
    "out_degree": "OutDegree",
    "txn_frequency": "TxnFrequency",
    "pagerank": "PageRank",
    "betweenness": "Betweenness",
}
NODE_FEATURE_COLUMNS = [FAMILY_COLUMNS[f] for f in GRAPH_FAMILIES]
ENDPOINT_PREFIXES = ("Sender", "Beneficiary")
SENDER_HISTORY = "Sender_has_graph_history"
BENEFICIARY_HISTORY = "Beneficiary_has_graph_history"
COMBINED_HISTORY = "has_graph_history"


class GraphFeatureError(RuntimeError):
    """Raised when a graph feature cannot be computed as specified."""


def graph_feature_names() -> list[str]:
    """The 12 endpoint-prefixed graph-feature columns, sender block first."""
    return [f"{prefix}_{column}" for prefix in ENDPOINT_PREFIXES for column in NODE_FEATURE_COLUMNS]


def history_indicator_names(mode: str) -> list[str]:
    return [SENDER_HISTORY, BENEFICIARY_HISTORY] if mode == "per_endpoint" else [COMBINED_HISTORY]


def family_feature_names(family: str) -> list[str]:
    """Both endpoint variants of one graph-feature family (removed together in ablation)."""
    column = FAMILY_COLUMNS[family]
    return [f"{prefix}_{column}" for prefix in ENDPOINT_PREFIXES]


# --------------------------------------------------------------------------- degree families

def degree_features(graph: TransactionGraph) -> dict[str, np.ndarray]:
    """Out-degree, in-degree and union degree on the aggregated directed graph."""
    n = graph.n_nodes
    out_degree = np.bincount(graph.edge_src, minlength=n).astype(np.float64)
    in_degree = np.bincount(graph.edge_dst, minlength=n).astype(np.float64)
    # |N_in U N_out|: distinct (node, neighbour) pairs over both edge directions.
    node = np.concatenate([graph.edge_src, graph.edge_dst])
    neighbour = np.concatenate([graph.edge_dst, graph.edge_src])
    pairs = np.unique(node * np.int64(max(n, 1)) + neighbour)
    degree = np.bincount(pairs // max(n, 1), minlength=n).astype(np.float64)
    return {"Degree": degree, "InDegree": in_degree, "OutDegree": out_degree}


# --------------------------------------------------------------------------- PageRank

def weighted_pagerank(
    graph: TransactionGraph,
    alpha: float = 0.85,
    tol: float = 1e-6,
    max_iter: int = 100,
    tol_scaling: str = "networkx",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Weighted PageRank by power iteration (same algorithm as ``networkx.pagerank``).

    The transition matrix is the row-normalised matrix of cumulative amounts
    ``w_ij``.  Teleportation is uniform, and the rank mass of dangling nodes
    (no outgoing weight) is redistributed uniformly.  The start vector is
    uniform, so the computation is deterministic and needs no random seed.

    ``tol_scaling='networkx'`` stops when the L1 change is below ``N * tol``
    (NetworkX's criterion); ``'absolute'`` stops when it is below ``tol``.
    """
    n = graph.n_nodes
    if n == 0:
        return np.zeros(0), {"converged": True, "iterations": 0, "final_l1_error": 0.0}
    if (graph.edge_weight < 0).any():
        raise GraphFeatureError("Negative cumulative edge weights are not valid PageRank weights")
    adjacency = sp.csr_array((graph.edge_weight, (graph.edge_src, graph.edge_dst)), shape=(n, n), dtype=np.float64)
    out_weight = np.asarray(adjacency.sum(axis=1)).ravel()
    inverse = np.zeros(n)
    nonzero = out_weight != 0
    inverse[nonzero] = 1.0 / out_weight[nonzero]
    transition = sp.dia_array((inverse, 0), shape=(n, n)).tocsr() @ adjacency
    rank = np.repeat(1.0 / n, n)
    teleport = np.repeat(1.0 / n, n)
    dangling = np.where(~nonzero)[0]
    threshold = n * tol if tol_scaling == "networkx" else tol
    error = float("inf")
    for iteration in range(1, int(max_iter) + 1):
        previous = rank
        rank = alpha * (previous @ transition + previous[dangling].sum() * teleport) + (1.0 - alpha) * teleport
        error = float(np.abs(rank - previous).sum())
        if error < threshold:
            return rank, {"converged": True, "iterations": iteration, "final_l1_error": error,
                          "n_dangling_nodes": int(len(dangling)), "stop_threshold": float(threshold)}
    return rank, {"converged": False, "iterations": int(max_iter), "final_l1_error": error,
                  "n_dangling_nodes": int(len(dangling)), "stop_threshold": float(threshold)}


# --------------------------------------------------------------------------- betweenness

def select_pivots(n_nodes: int, k: int, seed: int) -> np.ndarray:
    """Source pivots for sampled Brandes: the same draw NetworkX makes for an integer seed.

    ``networkx.betweenness_centrality(G, k, seed)`` draws
    ``random.Random(seed).sample(list(G.nodes()), k)``; with nodes ``0..n-1``
    inserted in order this is identical to the draw below.  If ``k >= n`` every
    node is a source and the result is exact.
    """
    if k >= n_nodes:
        return np.arange(n_nodes, dtype=np.int64)
    return np.asarray(random.Random(int(seed)).sample(range(n_nodes), int(k)), dtype=np.int64)


def _csr_without_self_loops(src: np.ndarray, dst: np.ndarray, values: np.ndarray, n: int):
    keep = src != dst  # a self-loop can never lie on a shortest path between distinct nodes
    matrix = sp.csr_array((values[keep], (src[keep], dst[keep])), shape=(n, n), dtype=np.float64)
    matrix.sort_indices()
    return matrix.indptr.astype(np.int64), matrix.indices.astype(np.int64), matrix.data.astype(np.float64)


def _numba_kernels():
    """Import (and JIT-compile on first use) the Numba Brandes kernels."""
    from aml_pipeline._brandes_numba import brandes_chunks, brandes_source

    return brandes_source, brandes_chunks


def rescale_betweenness(raw: np.ndarray, n: int, pivots: np.ndarray, sampled: bool, normalized: bool) -> np.ndarray:
    """Rescale accumulated dependencies exactly as NetworkX (>= 3.5) does for directed graphs.

    With ``endpoints=False`` a node cannot be an endpoint of a path it lies on,
    so a sampled source node is rescaled over ``k - 1`` sources and every other
    node over ``k`` sources.
    """
    values = raw.astype(np.float64).copy()
    big_n = n - 1
    if big_n < 2:
        return values
    k = len(pivots)
    if not sampled:
        scale = 1.0 / (big_n * (big_n - 1)) if normalized else 1.0
        return values * scale
    if k < 2:
        raise GraphFeatureError("Sampled betweenness needs at least 2 source pivots")
    if normalized:
        scale_source = 1.0 / ((k - 1) * (big_n - 1))
        scale_other = 1.0 / (k * (big_n - 1))
    else:
        scale_source = big_n / (k - 1)
        scale_other = big_n / k
    scale = np.full(n, scale_other)
    scale[pivots] = scale_source
    return values * scale


def pivot_betweenness(
    graph: TransactionGraph,
    k_pivots: int = 1000,
    pivot_seed: int = 0,
    epsilon: float = 1.0,
    normalized: bool = True,
    backend: str = "numba",
    accumulation_chunks: int = 16,
    n_threads: int | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Weighted directed betweenness with pivot-sampled Brandes.

    Shortest paths use ``d_ij = 1 / (w_ij + epsilon)`` so that routes carrying
    the largest cumulative value are the shortest (proposal 7.5).
    """
    n = graph.n_nodes
    info: dict[str, Any] = {"k_requested": int(k_pivots), "pivot_seed": int(pivot_seed), "epsilon": float(epsilon),
                            "normalized": bool(normalized), "backend": backend}
    if n == 0:
        return np.zeros(0), {**info, "k_effective": 0, "sampled": False}
    if (graph.edge_weight + epsilon <= 0).any():
        raise GraphFeatureError("w_ij + epsilon must be positive to define a shortest-path distance")
    pivots = select_pivots(n, k_pivots, pivot_seed)
    sampled = len(pivots) < n
    info.update({"k_effective": int(len(pivots)), "sampled": bool(sampled)})
    distance = edge_distance(graph.edge_weight, epsilon)

    if backend == "networkx":
        import networkx as nx

        digraph = to_networkx(graph, epsilon)
        digraph.remove_edges_from(list(nx.selfloop_edges(digraph)))
        result = nx.betweenness_centrality(
            digraph, k=int(len(pivots)) if sampled else None, normalized=normalized,
            weight="distance", endpoints=False, seed=int(pivot_seed))
        return np.array([result[i] for i in range(n)], dtype=np.float64), info
    if backend != "numba":
        raise GraphFeatureError(f"Unknown betweenness backend '{backend}'")

    import numba

    _, brandes_chunks = _numba_kernels()
    indptr, indices, weights = _csr_without_self_loops(graph.edge_src, graph.edge_dst, distance, n)
    t_indptr, t_indices, t_weights = _csr_without_self_loops(graph.edge_dst, graph.edge_src, distance, n)
    previous_threads = numba.get_num_threads()
    if n_threads:
        numba.set_num_threads(max(1, min(int(n_threads), numba.config.NUMBA_NUM_THREADS)))
    try:
        raw = brandes_chunks(pivots, n, indptr, indices, weights, t_indptr, t_indices, t_weights,
                             int(accumulation_chunks))
    finally:
        numba.set_num_threads(previous_threads)
    info["accumulation_chunks"] = int(accumulation_chunks)
    return rescale_betweenness(raw, n, pivots, sampled, normalized), info


# --------------------------------------------------------------------------- assembly

def compute_node_features(graph: TransactionGraph, graph_cfg: dict[str, Any], n_threads: int | None = None
                          ) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute all six families for every node of ``graph``."""
    timings: dict[str, float] = {}
    start = time.perf_counter()
    degrees = degree_features(graph)
    timings["degree_s"] = time.perf_counter() - start

    pr_cfg = graph_cfg["pagerank"]
    start = time.perf_counter()
    pagerank, pr_info = weighted_pagerank(graph, alpha=float(pr_cfg["alpha"]), tol=float(pr_cfg["tol"]),
                                          max_iter=int(pr_cfg["max_iter"]), tol_scaling=str(pr_cfg["tol_scaling"]))
    timings["pagerank_s"] = time.perf_counter() - start
    if not pr_info["converged"]:
        message = (f"PageRank did not converge within {pr_cfg['max_iter']} iterations "
                   f"(final L1 error {pr_info['final_l1_error']:.3e})")
        if pr_cfg.get("on_nonconvergence", "error") == "error":
            raise GraphFeatureError(message)
        log.warning(message)

    bc_cfg = graph_cfg["betweenness"]
    start = time.perf_counter()
    betweenness, bc_info = pivot_betweenness(
        graph, k_pivots=int(bc_cfg["k_pivots"]), pivot_seed=int(bc_cfg["pivot_seed"]),
        epsilon=float(bc_cfg["epsilon"]), normalized=bool(bc_cfg["normalized"]), backend=str(bc_cfg["backend"]),
        accumulation_chunks=int(bc_cfg["accumulation_chunks"]), n_threads=n_threads)
    timings["betweenness_s"] = time.perf_counter() - start

    table = pd.DataFrame({
        "account_code": graph.node_ids.astype(np.int64),
        "Degree": degrees["Degree"],
        "InDegree": degrees["InDegree"],
        "OutDegree": degrees["OutDegree"],
        "TxnFrequency": graph.txn_frequency,
        "PageRank": pagerank,
        "Betweenness": betweenness,
    })
    info = {"pagerank": {**pr_info, **{k: pr_cfg[k] for k in ("alpha", "tol", "max_iter", "tol_scaling")}},
            "betweenness": bc_info, "timings": timings}
    return table, info


def attach_graph_features(
    sender_ids: np.ndarray,
    beneficiary_ids: np.ndarray,
    node_table: pd.DataFrame,
    n_account_codes: int,
    history_indicator: str = "per_endpoint",
) -> tuple[np.ndarray, list[str]]:
    """Join account-level descriptors onto transaction rows.

    Returns the 12 endpoint feature columns followed by the graph-history
    indicator column(s).  An endpoint whose account is not a node of the graph
    (no transactional history in the fold) receives the documented default
    vector of zeros and indicator 0.
    """
    lookup = np.full(int(n_account_codes), -1, dtype=np.int64)
    lookup[node_table["account_code"].to_numpy(dtype=np.int64)] = np.arange(len(node_table), dtype=np.int64)
    values = node_table[NODE_FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    blocks: list[np.ndarray] = []
    indicators: list[np.ndarray] = []
    for ids in (sender_ids, beneficiary_ids):
        index = lookup[np.asarray(ids, dtype=np.int64)]
        known = index >= 0
        block = np.zeros((len(index), len(NODE_FEATURE_COLUMNS)), dtype=np.float64)
        block[known] = values[index[known]]
        blocks.append(block)
        indicators.append(known.astype(np.float64))
    if history_indicator == "per_endpoint":
        indicator_block = np.column_stack(indicators)
    elif history_indicator == "combined":
        indicator_block = (indicators[0] * indicators[1])[:, None]
    else:
        raise ValueError("history_indicator must be 'per_endpoint' or 'combined'")
    matrix = np.hstack(blocks + [indicator_block])
    return matrix, graph_feature_names() + history_indicator_names(history_indicator)


# --------------------------------------------------------------------------- fold cache

def graph_artifact_paths(cfg: Config, tag: str, scope: str) -> dict[str, Path]:
    return {
        "features": cfg.artifacts_dir / "features" / tag / f"graph_features_{scope}.parquet",
        "meta": cfg.artifacts_dir / "graphs" / tag / f"graph_{scope}.json",
        "edges": cfg.artifacts_dir / "graphs" / tag / f"edges_{scope}.parquet",
    }


def compute_or_load_graph_features(
    cfg: Config,
    dataset_hash: str,
    tag: str,
    scope: str,
    sender_ids: np.ndarray,
    beneficiary_ids: np.ndarray,
    amounts: np.ndarray,
    train_rows_digest: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fold-indexed, provenance-checked cache of account-level graph features.

    ``scope`` identifies the training partition (``outer``, ``inner1`` ...,
    ``full``).  The cache is valid only for the same dataset hash, graph
    settings and exact training-row set (``train_rows_digest``).
    """
    graph_cfg = cfg.section("graph")
    settings = {k: graph_cfg[k] for k in ("edge_amount_column", "self_loops", "pagerank", "betweenness")}
    identity = {"fold": tag, "scope": scope, "train_rows_digest": train_rows_digest, "profile": cfg.profile}
    fp = fingerprint("graph_features", dataset_hash, identity, settings)
    paths = graph_artifact_paths(cfg, tag, scope)
    cached = load_if_valid(paths["meta"], fp, (paths["features"],))
    if cached is not None:
        return pd.read_parquet(paths["features"]), cached

    start = time.perf_counter()
    graph = build_transaction_graph(sender_ids, beneficiary_ids, amounts, self_loops=str(graph_cfg["self_loops"]))
    build_seconds = time.perf_counter() - start
    table, info = compute_node_features(graph, graph_cfg, n_threads=int(cfg.get("compute.numba_threads")))
    atomic_write_parquet(paths["features"], table)
    if bool(graph_cfg.get("save_edge_tables", False)):
        atomic_write_parquet(paths["edges"], pd.DataFrame({
            "sender_code": graph.node_ids[graph.edge_src], "beneficiary_code": graph.node_ids[graph.edge_dst],
            "cumulative_amount": graph.edge_weight, "n_transactions": graph.edge_count}))
    meta = {
        "status": "complete",
        "fingerprint": fp,
        "run_profile": cfg.profile,
        "created_at": utc_now(),
        "fold": tag,
        "scope": scope,
        "dataset_hash": dataset_hash,
        "train_rows_digest": train_rows_digest,
        "graph_settings": settings,
        "seeds": {"pivot_seed": graph_cfg["betweenness"]["pivot_seed"],
                  "pagerank": "deterministic (uniform start vector, no random seed)"},
        "n_nodes": graph.n_nodes,
        "n_aggregated_edges": graph.n_edges,
        "n_self_loop_edges": graph.n_self_loop_edges,
        "n_training_transactions": graph.n_transactions,
        "n_self_transfer_records": graph.n_self_transfer_records,
        "n_missing_amounts": graph.n_missing_amounts,
        "graph_build_seconds": build_seconds,
        "feature_info": info,
        "default_feature_vector": {c: 0.0 for c in NODE_FEATURE_COLUMNS},
        "software_versions": {k: v for k, v in package_versions().items()
                              if k in ("numpy", "scipy", "pandas", "networkx", "numba", "pyarrow")},
    }
    atomic_write_json(paths["meta"], meta)
    log.info("Graph %s/%s: %d nodes, %d edges, betweenness %.1fs (k=%d)", tag, scope, graph.n_nodes, graph.n_edges,
             info["timings"]["betweenness_s"], info["betweenness"]["k_effective"])
    return table, meta
