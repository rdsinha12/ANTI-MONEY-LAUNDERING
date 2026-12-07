"""Transaction graph topology and the six graph-feature families."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from aml_pipeline import graph_features as gf
from aml_pipeline.graph_construction import build_transaction_graph, edge_distance, to_networkx
from aml_pipeline.reproducibility import read_json

# Hand-made multigraph over accounts {10, 20, 30, 40}:
#   10->20 (100), 10->20 (50), 20->30 (10), 30->10 (5), 30->30 (7, self-transfer), 40->20 (1)
SENDERS = np.array([10, 10, 20, 30, 30, 40])
BENEFICIARIES = np.array([20, 20, 30, 10, 30, 20])
AMOUNTS = np.array([100.0, 50.0, 10.0, 5.0, 7.0, 1.0])


def _random_graph(seed: int = 0, n_accounts: int = 40, n_transactions: int = 260):
    rng = np.random.default_rng(seed)
    senders = rng.integers(0, n_accounts, n_transactions)
    beneficiaries = rng.integers(0, n_accounts, n_transactions)
    amounts = np.round(np.exp(rng.normal(5, 2, n_transactions)), 2)
    return build_transaction_graph(senders, beneficiaries, amounts)


def test_aggregation_keeps_cumulative_amount_and_transaction_count():
    graph = build_transaction_graph(SENDERS, BENEFICIARIES, AMOUNTS)
    assert list(graph.node_ids) == [10, 20, 30, 40]
    edges = {(int(graph.node_ids[s]), int(graph.node_ids[d])): (w, m)
             for s, d, w, m in zip(graph.edge_src, graph.edge_dst, graph.edge_weight, graph.edge_count)}
    assert edges[(10, 20)] == (150.0, 2)               # repeated transfers aggregated: w_ij, m_ij
    assert edges[(30, 30)] == (7.0, 1)                 # self-loop kept (A_ii = 1)
    assert graph.n_edges == 5 and graph.n_transactions == 6 and graph.n_self_transfer_records == 1
    dropped = build_transaction_graph(SENDERS, BENEFICIARIES, AMOUNTS, self_loops="drop")
    assert dropped.n_edges == 4 and dropped.n_self_loop_edges == 0


def test_degree_families_and_transaction_frequency():
    graph = build_transaction_graph(SENDERS, BENEFICIARIES, AMOUNTS)
    degrees = gf.degree_features(graph)
    by_account = lambda values: dict(zip(graph.node_ids.tolist(), values.tolist()))  # noqa: E731
    assert by_account(degrees["OutDegree"]) == {10: 1, 20: 1, 30: 2, 40: 1}      # distinct accounts paid
    assert by_account(degrees["InDegree"]) == {10: 1, 20: 2, 30: 2, 40: 0}       # distinct accounts received from
    assert by_account(degrees["Degree"]) == {10: 2, 20: 3, 30: 3, 40: 1}         # |N_in U N_out|
    # Frequency counts RAW records (multigraph), a self-transfer counts once for its account.
    assert by_account(graph.txn_frequency) == {10: 3, 20: 4, 30: 3, 40: 1}


def test_degree_is_union_not_sum_of_in_and_out():
    graph = build_transaction_graph(np.array([1, 2]), np.array([2, 1]), np.array([5.0, 5.0]))
    degrees = gf.degree_features(graph)
    assert degrees["InDegree"].tolist() == [1, 1] and degrees["OutDegree"].tolist() == [1, 1]
    assert degrees["Degree"].tolist() == [1, 1]        # the same counterpart in both directions counts once


def test_weighted_pagerank_matches_networkx_with_proposal_settings():
    graph = _random_graph(1)
    rank, info = gf.weighted_pagerank(graph, alpha=0.85, tol=1e-6, max_iter=100, tol_scaling="networkx")
    reference = nx.pagerank(to_networkx(graph), alpha=0.85, tol=1e-6, max_iter=100, weight="weight")
    assert info["converged"] and info["iterations"] <= 100
    assert np.allclose(rank, [reference[i] for i in range(graph.n_nodes)], atol=1e-12)
    assert rank.sum() == pytest.approx(1.0)
    # The configured default: absolute tolerance = NetworkX with tol / N; needs more iterations, stays below 100.
    strict, strict_info = gf.weighted_pagerank(graph, alpha=0.85, tol=1e-6, max_iter=100, tol_scaling="absolute")
    strict_reference = nx.pagerank(to_networkx(graph), alpha=0.85, tol=1e-6 / graph.n_nodes, max_iter=100, weight="weight")
    assert strict_info["converged"] and info["iterations"] <= strict_info["iterations"] <= 90
    assert strict_info["final_l1_error"] < 1e-6
    assert np.allclose(strict, [strict_reference[i] for i in range(graph.n_nodes)], atol=1e-12)
    unweighted = nx.pagerank(to_networkx(graph), alpha=0.85, tol=1e-6, max_iter=100, weight=None)
    assert not np.allclose(rank, [unweighted[i] for i in range(graph.n_nodes)], atol=1e-6)  # weights matter


def test_pagerank_dangling_mass_is_redistributed_uniformly_and_nonconvergence_is_flagged():
    graph = build_transaction_graph(np.array([0, 1]), np.array([1, 2]), np.array([3.0, 4.0]))  # node 2 is dangling
    rank, info = gf.weighted_pagerank(graph)
    assert info["n_dangling_nodes"] == 1 and rank.sum() == pytest.approx(1.0)
    _, strict = gf.weighted_pagerank(_random_graph(2), tol=1e-15, max_iter=2, tol_scaling="absolute")
    assert strict["converged"] is False and strict["iterations"] == 2
    with pytest.raises(gf.GraphFeatureError):
        gf.compute_node_features(_random_graph(2), {
            "pagerank": {"alpha": 0.85, "tol": 1e-15, "max_iter": 2, "tol_scaling": "absolute", "on_nonconvergence": "error"},
            "betweenness": {"k_pivots": 5, "pivot_seed": 1, "epsilon": 1.0, "normalized": True, "backend": "numba",
                            "accumulation_chunks": 4}})


def test_shortest_path_distance_is_inverse_cumulative_amount_plus_epsilon():
    weights = np.array([0.0, 1.0, 99.0, 1e12])
    distance = edge_distance(weights, epsilon=1.0)
    assert np.allclose(distance, [1.0, 0.5, 0.01, 1.0 / (1e12 + 1.0)])
    assert np.all(distance <= 1.0) and np.all(np.diff(distance) < 0)   # bounded, strictly decreasing in value
    with pytest.raises(ValueError):
        edge_distance(weights, epsilon=0.0)
    digraph = to_networkx(build_transaction_graph(SENDERS, BENEFICIARIES, AMOUNTS), epsilon=1.0)
    assert digraph[0][1]["distance"] == pytest.approx(1.0 / 151.0) and digraph[0][1]["weight"] == 150.0


def test_exact_betweenness_matches_networkx_on_inverse_amount_distances():
    graph = _random_graph(3)
    values, info = gf.pivot_betweenness(graph, k_pivots=10_000, pivot_seed=5, epsilon=1.0)
    digraph = to_networkx(graph, epsilon=1.0)
    reference = nx.betweenness_centrality(digraph, normalized=True, weight="distance")
    assert info["sampled"] is False and info["k_effective"] == graph.n_nodes
    assert np.allclose(values, [reference[i] for i in range(graph.n_nodes)], atol=1e-12)
    # Using the raw amount as the distance would give a different answer - it must never be used.
    raw_amount = nx.betweenness_centrality(digraph, normalized=True, weight="weight")
    assert not np.allclose(values, [raw_amount[i] for i in range(graph.n_nodes)], atol=1e-6)


@pytest.mark.parametrize("k", [2, 7, 25])
def test_pivot_sampled_betweenness_matches_networkx_for_the_same_seed(k):
    graph = _random_graph(4, n_accounts=60, n_transactions=400)
    values, info = gf.pivot_betweenness(graph, k_pivots=k, pivot_seed=20260901, epsilon=1.0)
    reference = nx.betweenness_centrality(to_networkx(graph, 1.0), k=k, normalized=True, weight="distance",
                                          seed=20260901)
    assert info["sampled"] is True and info["k_effective"] == k
    assert np.allclose(values, [reference[i] for i in range(graph.n_nodes)], atol=1e-12)
    networkx_backend, _ = gf.pivot_betweenness(graph, k_pivots=k, pivot_seed=20260901, backend="networkx")
    assert np.allclose(values, networkx_backend, atol=1e-12)


def test_betweenness_is_seeded_and_independent_of_thread_count():
    graph = _random_graph(6, n_accounts=80, n_transactions=500)
    one, _ = gf.pivot_betweenness(graph, k_pivots=20, pivot_seed=11, n_threads=1)
    two, _ = gf.pivot_betweenness(graph, k_pivots=20, pivot_seed=11, n_threads=2)
    other_seed, _ = gf.pivot_betweenness(graph, k_pivots=20, pivot_seed=12, n_threads=1)
    assert np.array_equal(one, two)                    # bit-identical regardless of threads
    assert not np.array_equal(one, other_seed)
    assert list(gf.select_pivots(80, 20, 11)) == list(gf.select_pivots(80, 20, 11))


def test_twelve_endpoint_columns_and_history_defaults():
    names = gf.graph_feature_names()
    assert len(names) == 12 and "Sender_PageRank" in names and "Beneficiary_PageRank" in names
    assert gf.family_feature_names("betweenness") == ["Sender_Betweenness", "Beneficiary_Betweenness"]
    table = pd.DataFrame({"account_code": [3, 5], "Degree": [2.0, 4.0], "InDegree": [1.0, 3.0], "OutDegree": [1.0, 2.0],
                          "TxnFrequency": [6.0, 9.0], "PageRank": [0.4, 0.6], "Betweenness": [0.1, 0.2]})
    matrix, columns = gf.attach_graph_features(np.array([3, 7]), np.array([5, 3]), table, n_account_codes=10)
    assert columns == names + [gf.SENDER_HISTORY, gf.BENEFICIARY_HISTORY]
    assert matrix.shape == (2, 14)
    assert matrix[0, :6].tolist() == [2.0, 1.0, 1.0, 6.0, 0.4, 0.1]          # sender = account 3
    assert matrix[0, 6:12].tolist() == [4.0, 3.0, 2.0, 9.0, 0.6, 0.2]        # beneficiary = account 5
    assert matrix[1, :6].tolist() == [0.0] * 6                                # account 7 has no graph history
    assert matrix[:, 12].tolist() == [1.0, 0.0] and matrix[:, 13].tolist() == [1.0, 1.0]
    combined, combined_names = gf.attach_graph_features(np.array([3, 7]), np.array([5, 3]), table, 10, "combined")
    assert combined_names[-1] == gf.COMBINED_HISTORY and combined[:, -1].tolist() == [1.0, 0.0]


def test_graph_feature_cache_records_provenance_and_is_validated(cfg, monkeypatch):
    rng = np.random.default_rng(0)
    senders, beneficiaries = rng.integers(0, 30, 200), rng.integers(0, 30, 200)
    amounts = rng.random(200) * 100
    args = (cfg, "datasethash", "repeat1_fold1", "outer", senders, beneficiaries, amounts)
    table, meta = gf.compute_or_load_graph_features(*args, "digestA")
    paths = gf.graph_artifact_paths(cfg, "repeat1_fold1", "outer")
    stored = read_json(paths["meta"])
    assert paths["features"].exists() and paths["edges"].exists()
    assert stored["dataset_hash"] == "datasethash" and stored["train_rows_digest"] == "digestA"
    assert stored["seeds"]["pivot_seed"] == cfg.get("graph.betweenness.pivot_seed")
    assert stored["graph_settings"]["pagerank"]["alpha"] == 0.85
    assert {"numpy", "networkx", "numba"} <= set(stored["software_versions"])
    assert stored["default_feature_vector"] == {c: 0.0 for c in gf.NODE_FEATURE_COLUMNS}

    calls = {"n": 0}
    original = gf.compute_node_features

    def counting(*a, **k):
        calls["n"] += 1
        return original(*a, **k)

    monkeypatch.setattr(gf, "compute_node_features", counting)
    again, _ = gf.compute_or_load_graph_features(*args, "digestA")
    assert calls["n"] == 0 and again.equals(table)                 # valid cache reused
    gf.compute_or_load_graph_features(*args, "digestB")            # different training rows -> recomputed
    assert calls["n"] == 1
    gf.compute_or_load_graph_features(cfg, "otherhash", "repeat1_fold1", "outer", senders, beneficiaries, amounts,
                                      "digestB")                   # different dataset hash -> recomputed
    assert calls["n"] == 2
