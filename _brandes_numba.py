"""Numba kernels for weighted, directed, pivot-sampled Brandes betweenness.

Kept in their own module so that Numba can cache the compiled machine code on
disk.  The algorithm follows ``networkx.betweenness_centrality`` (Dijkstra
single-source shortest paths followed by Brandes dependency accumulation with
``endpoints=False``); predecessor sets are recovered from the transposed graph
by testing ``dist[v] + d(v, w) == dist[w]``, which evaluates the very same
floating-point expression that produced ``dist[w]``.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange


@njit(cache=True, nogil=True)
def brandes_source(source, indptr, indices, weights, t_indptr, t_indices, t_weights,
                   dist, sigma, delta, done, order, heap_d, heap_v, out):
    """Accumulate the dependencies of one source pivot into ``out``."""
    # ---- Dijkstra from `source` with a binary heap and lazy deletion
    n_order = 0
    dist[source] = 0.0
    heap_d[0] = 0.0
    heap_v[0] = source
    heap_size = 1
    while heap_size > 0:
        d = heap_d[0]
        v = heap_v[0]
        heap_size -= 1
        if heap_size > 0:
            last_d = heap_d[heap_size]
            last_v = heap_v[heap_size]
            i = 0
            while True:
                child = 2 * i + 1
                if child >= heap_size:
                    break
                if child + 1 < heap_size and heap_d[child + 1] < heap_d[child]:
                    child += 1
                if heap_d[child] < last_d:
                    heap_d[i] = heap_d[child]
                    heap_v[i] = heap_v[child]
                    i = child
                else:
                    break
            heap_d[i] = last_d
            heap_v[i] = last_v
        if done[v]:
            continue
        done[v] = True
        order[n_order] = v
        n_order += 1
        for e in range(indptr[v], indptr[v + 1]):
            w = indices[e]
            if done[w]:
                continue
            candidate = d + weights[e]
            if candidate < dist[w]:
                dist[w] = candidate
                i = heap_size
                heap_size += 1
                while i > 0:
                    parent = (i - 1) // 2
                    if heap_d[parent] > candidate:
                        heap_d[i] = heap_d[parent]
                        heap_v[i] = heap_v[parent]
                        i = parent
                    else:
                        break
                heap_d[i] = candidate
                heap_v[i] = w
    # ---- number of shortest paths, in non-decreasing distance order
    sigma[source] = 1.0
    for k in range(1, n_order):
        w = order[k]
        dw = dist[w]
        total = 0.0
        for e in range(t_indptr[w], t_indptr[w + 1]):
            v = t_indices[e]
            if done[v] and dist[v] + t_weights[e] == dw:
                total += sigma[v]
        sigma[w] = total
    # ---- dependency accumulation (Brandes); the source itself is excluded
    for k in range(n_order - 1, 0, -1):
        w = order[k]
        dw = dist[w]
        if sigma[w] > 0.0:
            coefficient = (1.0 + delta[w]) / sigma[w]
            for e in range(t_indptr[w], t_indptr[w + 1]):
                v = t_indices[e]
                if done[v] and dist[v] + t_weights[e] == dw:
                    delta[v] += sigma[v] * coefficient
        out[w] += delta[w]
    # ---- reset only the touched entries
    for k in range(n_order):
        v = order[k]
        dist[v] = np.inf
        sigma[v] = 0.0
        delta[v] = 0.0
        done[v] = False


@njit(parallel=True, cache=True)
def brandes_chunks(pivots, n, indptr, indices, weights, t_indptr, t_indices, t_weights, n_chunks):
    """Sum the dependencies of all pivots.

    Pivot ``i`` is always accumulated in chunk ``i mod n_chunks`` and the chunks
    are summed in index order, so the floating-point result is independent of
    the number of threads.
    """
    partial = np.zeros((n_chunks, n))
    n_edges = indices.shape[0]
    for c in prange(n_chunks):
        dist = np.full(n, np.inf)
        sigma = np.zeros(n)
        delta = np.zeros(n)
        done = np.zeros(n, np.bool_)
        order = np.empty(n, np.int64)
        heap_d = np.empty(n_edges + 1)
        heap_v = np.empty(n_edges + 1, np.int64)
        for i in range(c, pivots.shape[0], n_chunks):
            brandes_source(pivots[i], indptr, indices, weights, t_indptr, t_indices, t_weights,
                           dist, sigma, delta, done, order, heap_d, heap_v, partial[c])
    total = np.zeros(n)
    for c in range(n_chunks):
        total += partial[c]
    return total
