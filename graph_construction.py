"""Directed transaction graph construction (proposal section 7.4).

* nodes   : every account identifier appearing as sender or beneficiary in the
            given (training-fold) transactions;
* raw data: a directed multigraph - one record per transaction;
* centrality graph: the multigraph aggregated to a simple directed graph over
            ordered account pairs, each edge carrying ``w_ij`` (cumulative
            amount i -> j) and ``m_ij`` (number of transactions i -> j);
* transaction frequency is counted on the raw multigraph records.

The function receives only the transactions it is allowed to see; the caller
(``nested_cv``) is responsible for passing training-partition rows only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TransactionGraph:
    """Aggregated directed graph plus multigraph record counts."""

    node_ids: np.ndarray          # global account codes of the nodes (sorted ascending)
    edge_src: np.ndarray          # local node index of the sender, per aggregated edge
    edge_dst: np.ndarray          # local node index of the beneficiary, per aggregated edge
    edge_weight: np.ndarray       # w_ij: cumulative transferred amount
    edge_count: np.ndarray        # m_ij: number of transactions on the edge
    txn_frequency: np.ndarray     # raw transaction records per node (as sender or beneficiary)
    n_transactions: int           # multigraph size (records used)
    n_self_transfer_records: int  # records with sender == beneficiary
    n_missing_amounts: int        # records whose amount was missing (contributing 0 to w_ij)
    self_loops: str               # "keep" | "drop" policy applied to the aggregated graph

    @property
    def n_nodes(self) -> int:
        return int(len(self.node_ids))

    @property
    def n_edges(self) -> int:
        return int(len(self.edge_src))

    @property
    def n_self_loop_edges(self) -> int:
        return int((self.edge_src == self.edge_dst).sum())


def build_transaction_graph(
    sender_ids: np.ndarray,
    beneficiary_ids: np.ndarray,
    amounts: np.ndarray,
    self_loops: str = "keep",
) -> TransactionGraph:
    """Build the aggregated directed graph from transaction records.

    Parameters
    ----------
    sender_ids, beneficiary_ids:
        Global integer account codes, one pair per transaction record.
    amounts:
        Transaction amounts used for the cumulative edge weight ``w_ij``.
    self_loops:
        ``"keep"`` retains aggregated edges i -> i (literal reading of
        ``A_ij = 1`` if at least one transaction from i to j exists);
        ``"drop"`` removes them from the aggregated graph.  Transaction
        frequency always counts self-transfer records (once per record).
    """
    if self_loops not in ("keep", "drop"):
        raise ValueError("self_loops must be 'keep' or 'drop'")
    sender_ids = np.asarray(sender_ids, dtype=np.int64)
    beneficiary_ids = np.asarray(beneficiary_ids, dtype=np.int64)
    amounts = np.asarray(amounts, dtype=np.float64)
    if not (len(sender_ids) == len(beneficiary_ids) == len(amounts)):
        raise ValueError("sender_ids, beneficiary_ids and amounts must have equal length")

    node_ids = np.unique(np.concatenate([sender_ids, beneficiary_ids]))
    n = len(node_ids)
    src = np.searchsorted(node_ids, sender_ids)
    dst = np.searchsorted(node_ids, beneficiary_ids)
    is_self = src == dst

    # Transaction frequency on the raw multigraph: one count per record per participating account.
    frequency = (np.bincount(src, minlength=n) + np.bincount(dst, minlength=n)
                 - np.bincount(src[is_self], minlength=n)).astype(np.float64)

    missing = np.isnan(amounts)
    clean_amounts = np.where(missing, 0.0, amounts)
    pair_key = src * np.int64(n) + dst
    unique_keys, inverse, counts = np.unique(pair_key, return_inverse=True, return_counts=True)
    weights = np.bincount(inverse, weights=clean_amounts, minlength=len(unique_keys))
    edge_src = (unique_keys // n).astype(np.int64)
    edge_dst = (unique_keys % n).astype(np.int64)
    if self_loops == "drop":
        keep = edge_src != edge_dst
        edge_src, edge_dst, weights, counts = edge_src[keep], edge_dst[keep], weights[keep], counts[keep]
    return TransactionGraph(
        node_ids=node_ids,
        edge_src=edge_src,
        edge_dst=edge_dst,
        edge_weight=weights.astype(np.float64),
        edge_count=counts.astype(np.int64),
        txn_frequency=frequency,
        n_transactions=int(len(sender_ids)),
        n_self_transfer_records=int(is_self.sum()),
        n_missing_amounts=int(missing.sum()),
        self_loops=self_loops,
    )


def to_networkx(graph: TransactionGraph, epsilon: float = 1.0):
    """Materialise the aggregated graph as a ``networkx.DiGraph`` (reference / testing use).

    Nodes are the local indices ``0..n-1`` inserted in order; edges carry
    ``weight`` (w_ij), ``count`` (m_ij) and ``distance`` = 1 / (w_ij + epsilon).
    """
    import networkx as nx

    digraph = nx.DiGraph()
    digraph.add_nodes_from(range(graph.n_nodes))
    distance = edge_distance(graph.edge_weight, epsilon)
    digraph.add_edges_from(
        (int(s), int(d), {"weight": float(w), "count": int(m), "distance": float(dist)})
        for s, d, w, m, dist in zip(graph.edge_src, graph.edge_dst, graph.edge_weight, graph.edge_count, distance)
    )
    return digraph


def edge_distance(edge_weight: np.ndarray, epsilon: float = 1.0) -> np.ndarray:
    """Shortest-path distance d_ij = 1 / (w_ij + epsilon)  (proposal section 7.5).

    Strictly decreasing in the cumulative amount and bounded by 1/epsilon; the
    raw amount itself is never used as a distance.
    """
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    return 1.0 / (np.asarray(edge_weight, dtype=np.float64) + float(epsilon))
