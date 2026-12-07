"""Resource preflight for the configured experiment (workload, memory, disk, time).

``preflight`` never starts the experiment.  It counts the work the
configuration implies, inspects the machine, and - with ``--benchmark`` -
measures real per-row costs on the configured dataset (one real graph build and
one fit per learner on a row sample) to extrapolate a rough wall-clock estimate.
The estimate is an order-of-magnitude planning aid, not a guarantee.
"""

from __future__ import annotations

import shutil
import time
from typing import Any

import numpy as np
import psutil

from aml_pipeline.config import GRAPH_FAMILIES, Config
from aml_pipeline.data_io import dataset_hashes, ingest
from aml_pipeline.graph_features import graph_feature_names, history_indicator_names
from aml_pipeline.reproducibility import atomic_write_json, atomic_write_text, get_logger, utc_now

log = get_logger("preflight")

PROPOSAL_MIN_RAM_GB = 32.0      # proposal section 8.3
PROPOSAL_MIN_DISK_GB = 256.0    # proposal section 8.3
BYTES_PER_VALUE = 4             # float32 model inputs


def workload(cfg: Config, n_rows: int, n_positive: int) -> dict[str, Any]:
    """Count units, model fits, resampling operations and graphs implied by the configuration."""
    n_outer = int(cfg.get("cv.outer_splits")) * int(cfg.get("cv.outer_repeats"))
    n_inner = int(cfg.get("cv.inner_splits"))
    n_iter = int(cfg.get("search.n_iter"))
    n_single = len(cfg.single_learners)
    n_strategies = len(cfg.imbalance_strategies)
    n_sets = len(cfg.main_feature_sets)
    stacking = 1 if cfg.stacking_enabled else 0
    restricted = bool(cfg.get("contingency.restrict_stacking_to_best_imbalance"))
    stacking_strategies = 1 if restricted else n_strategies
    fits_per_single_unit = n_iter * n_inner + 1
    main_units = n_outer * n_sets * n_strategies * n_single
    stacking_units = n_outer * n_sets * stacking_strategies * stacking
    ablation_enabled = bool(cfg.get("ablation.enabled"))
    retune = bool(cfg.get("ablation.retune"))
    n_base = len(cfg.get("stacking.base_learners"))
    ablation_fits_per_unit = fits_per_single_unit if retune else n_inner + 1
    ablation_single_min = n_outer * len(GRAPH_FAMILIES) if ablation_enabled else 0
    ablation_single_max = ablation_single_min * n_base
    policy = str(cfg.get("graph.inner_fold_policy"))
    graphs_per_fold = 1 + (n_inner if policy == "inner_train_graph" else 0)
    n_resampling_strategies = sum(1 for s in cfg.imbalance_strategies if s != "none")
    outer_train = int(round(n_rows * (1 - 1 / int(cfg.get("cv.outer_splits")))))
    inner_train = int(round(outer_train * (1 - 1 / n_inner)))
    n_features = (len(cfg.get("preprocessing.numeric_features")) + len(cfg.get("preprocessing.time_features"))
                  + len(cfg.get("preprocessing.frequency_encoded")) + len(graph_feature_names())
                  + len(history_indicator_names(str(cfg.get("graph.history_indicator")))))
    return {
        "n_outer_evaluations": n_outer, "n_inner_folds": n_inner, "search_iterations": n_iter,
        "n_single_learners": n_single, "n_imbalance_strategies": n_strategies, "n_main_feature_sets": n_sets,
        "stacking_enabled": bool(stacking), "stacking_restricted_to_best_imbalance": restricted,
        "main_units": main_units, "stacking_units": stacking_units,
        "ablation_units_if_single_learner_is_strongest": ablation_single_min,
        "ablation_units_if_stacking_is_strongest": ablation_single_max + ablation_single_min,
        "model_fits_main_grid": main_units * fits_per_single_unit,
        "meta_learner_fits_stacking": stacking_units * fits_per_single_unit,
        "model_fits_ablation_min": ablation_single_min * ablation_fits_per_unit,
        "model_fits_ablation_max": ablation_single_max * ablation_fits_per_unit,
        "graphs_main": n_outer * graphs_per_fold,
        "graphs_explained_model": 1 + (n_inner if (stacking and policy == "inner_train_graph") else 0),
        "betweenness_pivots_per_graph": int(cfg.get("graph.betweenness.k_pivots")),
        "resampling_operations_main": n_outer * n_sets * n_resampling_strategies * (n_inner + 1),
        "resampling_operations_ablation": (n_outer * len(GRAPH_FAMILIES) * (n_inner + 1)) if ablation_enabled else 0,
        "rows_total": int(n_rows), "positives_total": int(n_positive),
        "rows_outer_train": outer_train, "rows_inner_train": inner_train,
        "n_features_graph_set": int(n_features),
    }


def memory_estimate(work: dict[str, Any]) -> dict[str, Any]:
    """Rough peak memory of one outer fold (model inputs only; estimator memory comes on top)."""
    features = work["n_features_graph_set"]
    gigabyte = 1024**3
    base_matrices = (work["rows_outer_train"] + (work["rows_total"] - work["rows_outer_train"])
                     + work["n_inner_folds"] * (work["rows_inner_train"] + (work["rows_outer_train"] - work["rows_inner_train"]))
                     ) * features * BYTES_PER_VALUE
    # Oversampling to 1:1 roughly doubles every training matrix of the active cell.
    resampled = 2 * (work["rows_outer_train"] + work["n_inner_folds"] * work["rows_inner_train"]) * features * BYTES_PER_VALUE
    table = work["rows_total"] * 120
    transient = 2 * work["rows_outer_train"] * features * 8
    return {
        "fold_matrices_gb": round(base_matrices / gigabyte, 2),
        "resampled_training_matrices_gb": round(resampled / gigabyte, 2),
        "transaction_table_gb": round(table / gigabyte, 2),
        "transient_float64_assembly_gb": round(transient / gigabyte, 2),
        "estimated_peak_excluding_estimators_gb": round((base_matrices + resampled + table + transient) / gigabyte, 2),
        "note": "Estimators add to this (Random Forest and nearest-neighbour searches for ADASYN/ENN can add several GiB).",
    }


def disk_estimate(work: dict[str, Any]) -> dict[str, Any]:
    gigabyte = 1024**3
    units = work["main_units"] + work["stacking_units"] + work["ablation_units_if_stacking_is_strongest"]
    predictions = units * (work["rows_outer_train"] + (work["rows_total"] - work["rows_outer_train"])) * 4
    graphs = (work["graphs_main"] + work["graphs_explained_model"]) * 60 * 1024**2
    resampling_cache = 2 * (work["rows_outer_train"] + work["n_inner_folds"] * work["rows_inner_train"]) \
        * work["n_features_graph_set"] * BYTES_PER_VALUE
    return {"predictions_checkpoints_gb": round(predictions / gigabyte, 1),
            "graph_artifacts_gb": round(graphs / gigabyte, 1),
            "transient_resampling_cache_gb": round(resampling_cache / gigabyte, 1),
            "estimated_total_gb": round((predictions + graphs + resampling_cache) / gigabyte, 1)}


def benchmark(cfg: Config, work: dict[str, Any], benchmark_rows: int) -> dict[str, Any]:
    """Measure real costs on the configured dataset and extrapolate (rough, mostly linear in rows)."""
    from aml_pipeline.models import build_estimator, positive_scores, sample_candidates
    from aml_pipeline.nested_cv import Experiment
    from aml_pipeline.resampling import ResamplingError, resample_training

    exp = Experiment(cfg)
    outer = exp.outer_folds[0]
    tick = time.perf_counter()
    scope = exp.build_scope(outer.tag, "outer", outer.train_rows, outer.test_rows)
    scope_seconds = time.perf_counter() - tick
    graph_meta_path = cfg.artifacts_dir / "graphs" / outer.tag / "graph_outer.json"
    from aml_pipeline.reproducibility import read_json

    graph_meta = read_json(graph_meta_path)
    timings = graph_meta["feature_info"]["timings"]
    graph_seconds = graph_meta["graph_build_seconds"] + sum(timings.values())
    rng = np.random.default_rng(0)
    n = min(int(benchmark_rows), len(scope.y_train))
    positives = np.nonzero(scope.y_train == 1)[0]
    negatives = np.nonzero(scope.y_train == 0)[0]
    n_pos = max(min(len(positives), int(round(n * len(positives) / len(scope.y_train)))), min(len(positives), 20))
    sample = np.sort(np.concatenate([rng.choice(positives, n_pos, replace=False),
                                     rng.choice(negatives, n - n_pos, replace=False)]))
    x, y = np.ascontiguousarray(scope.x_train[sample]), scope.y_train[sample]
    learner_seconds: dict[str, Any] = {}
    for learner in cfg.single_learners:
        candidates = sample_candidates(cfg.get(f"learners.spaces.{learner}"), 3, int(cfg.get("search.tuning_seed")))
        durations = []
        for params in candidates:
            tick = time.perf_counter()
            model = build_estimator(learner, params, cfg.get(f"learners.fixed.{learner}", {}),
                                    int(cfg.get("seeds.model_seed")), exp.threads_for(learner))
            model.fit(x, y)
            positive_scores(model, x[: min(len(x), 50000)])
            durations.append(time.perf_counter() - tick)
        learner_seconds[learner] = {"mean_fit_seconds_on_sample": float(np.mean(durations)),
                                    "seconds_per_million_rows": float(np.mean(durations) / n * 1e6)}
    resampler_seconds: dict[str, Any] = {}
    for strategy in cfg.imbalance_strategies:
        if strategy == "none":
            continue
        tick = time.perf_counter()
        try:
            resample_training(x, y, strategy, exp._imbalance_settings(), 0, exp.n_jobs)
            resampler_seconds[strategy] = {"seconds_on_sample": time.perf_counter() - tick, "error": None}
        except ResamplingError as exc:
            resampler_seconds[strategy] = {"seconds_on_sample": None, "error": str(exc)}

    n_outer, n_inner, n_iter = work["n_outer_evaluations"], work["n_inner_folds"], work["search_iterations"]
    n_sets = work["n_main_feature_sets"]
    hours: dict[str, float] = {}
    total_fit_seconds = 0.0
    for learner, info in learner_seconds.items():
        per_row = info["seconds_per_million_rows"] / 1e6
        seconds = 0.0
        for strategy in cfg.imbalance_strategies:
            factor = 1.0 if strategy == "none" else 2.0
            seconds += n_outer * n_sets * per_row * factor * (
                n_iter * n_inner * work["rows_inner_train"] + work["rows_outer_train"])
        hours[learner] = round(seconds / 3600, 1)
        total_fit_seconds += seconds
    resampling_seconds = 0.0
    resampling_hours: dict[str, float | None] = {}
    for strategy, info in resampler_seconds.items():
        if info["seconds_on_sample"] is None:
            resampling_hours[strategy] = None
            continue
        per_row = info["seconds_on_sample"] / n
        seconds = n_outer * n_sets * per_row * (n_inner * work["rows_inner_train"] + work["rows_outer_train"])
        resampling_hours[strategy] = round(seconds / 3600, 1)
        resampling_seconds += seconds
    # ENN queries the k nearest neighbours of every row of the oversampled matrix. With more than 15 features
    # scikit-learn uses brute-force search, whose cost grows with the SQUARE of the number of rows.
    enn_quadratic_hours: float | None = None
    enn_info = resampler_seconds.get("smote_enn")
    if enn_info and enn_info["seconds_on_sample"] is not None:
        seconds = n_outer * n_sets * enn_info["seconds_on_sample"] * (
            n_inner * (work["rows_inner_train"] / n) ** 2 + (work["rows_outer_train"] / n) ** 2)
        enn_quadratic_hours = round(seconds / 3600, 1)
    graph_hours = (work["graphs_main"] + work["graphs_explained_model"]) * graph_seconds / 3600
    total_hours = total_fit_seconds / 3600 + resampling_seconds / 3600 + graph_hours
    return {
        "benchmark_rows": int(n), "measured_on": f"{outer.tag} outer training fold of the configured dataset",
        "graph_seconds_per_graph_measured": round(graph_seconds, 1),
        "graph_timings": timings, "graph_nodes": graph_meta["n_nodes"], "graph_edges": graph_meta["n_aggregated_edges"],
        "fold_matrix_build_seconds_measured": round(scope_seconds, 1),
        "learner_benchmark": learner_seconds, "resampler_benchmark": resampler_seconds,
        "estimated_hours_main_grid_by_learner": hours,
        "estimated_hours_resampling_lower_bound": resampling_hours,
        "estimated_hours_smote_enn_if_quadratic": enn_quadratic_hours,
        "estimated_hours_graphs": round(graph_hours, 1),
        "estimated_total_hours": round(total_hours, 1),
        "estimated_total_days": round(total_hours / 24, 1),
        "assumptions": [
            "Linear extrapolation in the number of training rows from the benchmark sample; tree ensembles and "
            "nearest-neighbour searches scale super-linearly, so true costs are likely HIGHER.",
            "Oversampled training matrices are assumed to be about twice the original size (1:1 balancing).",
            "Hyperparameter cost uses the mean of three sampled candidates per learner.",
            "Excludes ablation, stacking meta-search, explainability and reporting.",
            "SMOTE-ENN: ENN needs a k-NN query for every (oversampled) training row; the linear extrapolation is a "
            "lower bound and this step is expected to dominate.",
        ],
    }


def run_preflight(cfg: Config, do_benchmark: bool = False, benchmark_rows: int = 200_000, write: bool = True
                  ) -> dict[str, Any]:
    """Assemble the preflight report and (unless ``write`` is false) store it under ``results/preflight``."""
    hashes = dataset_hashes(cfg)
    meta = ingest(cfg, hashes)
    fraction = (cfg.get("dataset.sample", None) or {}).get("fraction") or 1.0
    work = workload(cfg, int(round(meta["n_rows_model_population"] * float(fraction))),
                    int(round(meta["n_laundering"] * float(fraction))))
    work["row_sample_fraction"] = float(fraction)
    memory = psutil.virtual_memory()
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    disk = shutil.disk_usage(cfg.artifacts_dir)
    machine = {
        "cpu_physical_cores": psutil.cpu_count(logical=False), "cpu_logical_cores": psutil.cpu_count(logical=True),
        "ram_total_gb": round(memory.total / 1024**3, 1), "ram_available_gb": round(memory.available / 1024**3, 1),
        "disk_free_gb": round(disk.free / 1024**3, 1),
        "configured_n_jobs": int(cfg.get("compute.n_jobs")), "configured_numba_threads": int(cfg.get("compute.numba_threads")),
    }
    mem = memory_estimate(work)
    dsk = disk_estimate(work)
    warnings: list[str] = []
    if cfg.profile == "research":
        if machine["ram_total_gb"] < PROPOSAL_MIN_RAM_GB:
            warnings.append(f"Installed RAM {machine['ram_total_gb']} GB is below the proposal's 32 GB minimum (section 8.3).")
        if machine["disk_free_gb"] < dsk["estimated_total_gb"] * 1.2:
            warnings.append(f"Free disk {machine['disk_free_gb']} GB is below the estimated need of "
                            f"{dsk['estimated_total_gb']} GB (+20% margin).")
    if machine["ram_available_gb"] < mem["estimated_peak_excluding_estimators_gb"] * 1.3:
        warnings.append(f"Currently available RAM {machine['ram_available_gb']} GB is below ~1.3x the estimated peak of "
                        f"{mem['estimated_peak_excluding_estimators_gb']} GB (before estimator memory). "
                        "Close other applications or expect swapping / MemoryError on the largest cells.")
    if machine["configured_n_jobs"] > (machine["cpu_logical_cores"] or 1):
        warnings.append("compute.n_jobs exceeds the number of logical cores.")
    report: dict[str, Any] = {
        "run_profile": cfg.profile, "generated_at": utc_now(), "config": cfg.config_path.as_posix(),
        "workload": work, "machine": machine, "memory_estimate": mem, "disk_estimate": dsk,
        "bottlenecks": [
            f"{work['model_fits_main_grid']:,} model fits in the main grid "
            f"({work['search_iterations']} candidates x {work['n_inner_folds']} inner folds + 1 refit, per unit).",
            f"{work['resampling_operations_main']:,} resampling operations on training partitions of "
            f"~{work['rows_inner_train']:,} to ~{work['rows_outer_train']:,} rows; SMOTE-ENN's edited-nearest-neighbour "
            "pass over the oversampled matrix is the most expensive single operation.",
            f"{work['graphs_main']} transaction graphs with {work['betweenness_pivots_per_graph']}-pivot betweenness.",
            "Random Forest and CatBoost fits on oversampled multi-million-row matrices.",
        ],
        "warnings": warnings,
        "benchmark": None,
    }
    if do_benchmark:
        log.info("Running preflight benchmark (%d rows)...", benchmark_rows)
        report["benchmark"] = benchmark(cfg, work, benchmark_rows)
        total = report["benchmark"]["estimated_total_hours"]
        if total > 24 * 7:
            warnings.append(f"Benchmark extrapolation: about {total:,.0f} hours ({total / 24:,.0f} days) of compute on this "
                            "machine for the main grid alone (lower bound). The full-research configuration is not "
                            "practical here without more hardware or an explicitly documented contingency.")
    if write:
        out_dir = cfg.results_dir / "preflight"
        atomic_write_json(out_dir / "preflight_report.json", report)
        atomic_write_text(out_dir / "preflight_report.md", render(report))
    return report


def render(report: dict[str, Any]) -> str:
    work, machine = report["workload"], report["machine"]
    lines = [
        "# Preflight report", "",
        f"- Run profile: **{report['run_profile']}**", f"- Generated: {report['generated_at']}",
        f"- Configuration: `{report['config']}`", "",
        "## Workload implied by the configuration", "",
        "| Item | Value |", "|---|---|",
    ]
    lines += [f"| {key} | {value:,} |" if isinstance(value, int) and not isinstance(value, bool) else f"| {key} | {value} |"
              for key, value in work.items()]
    lines += ["", "## Machine", "", "| Item | Value |", "|---|---|"]
    lines += [f"| {key} | {value} |" for key, value in machine.items()]
    lines += ["", "## Memory estimate (one outer fold)", ""] + [f"- {k}: {v}" for k, v in report["memory_estimate"].items()]
    lines += ["", "## Disk estimate", ""] + [f"- {k}: {v}" for k, v in report["disk_estimate"].items()]
    lines += ["", "## Main computational bottlenecks", ""] + [f"- {item}" for item in report["bottlenecks"]]
    bench = report.get("benchmark")
    if bench:
        lines += ["", "## Benchmark and time extrapolation (rough)", "",
                  f"- Measured on: {bench['measured_on']}; learner sample: {bench['benchmark_rows']:,} rows",
                  f"- One graph ({bench['graph_nodes']:,} nodes, {bench['graph_edges']:,} edges): "
                  f"{bench['graph_seconds_per_graph_measured']} s ({bench['graph_timings']})",
                  "", "| Learner | Fit on sample (s) | s per million rows | Est. hours, main grid |", "|---|---|---|---|"]
        for learner, info in bench["learner_benchmark"].items():
            lines.append(f"| {learner} | {info['mean_fit_seconds_on_sample']:.2f} | {info['seconds_per_million_rows']:.1f} | "
                         f"{bench['estimated_hours_main_grid_by_learner'][learner]:,} |")
        lines += ["", "| Resampler | Seconds on sample | Est. hours (lower bound) | Error |", "|---|---|---|---|"]
        for strategy, info in bench["resampler_benchmark"].items():
            lines.append(f"| {strategy} | {info['seconds_on_sample']} | "
                         f"{bench['estimated_hours_resampling_lower_bound'][strategy]} | {info['error']} |")
        quadratic = bench.get("estimated_hours_smote_enn_if_quadratic")
        if quadratic is not None:
            lines += ["", f"SMOTE-ENN with quadratic scaling of the nearest-neighbour search (brute force, the realistic "
                          f"case for {report['workload']['n_features_graph_set']} features): about **{quadratic:,} hours "
                          f"({quadratic / 24:,.0f} days)** for the main grid instead of the linear lower bound above."]
        lines += ["", f"**Estimated total: about {bench['estimated_total_hours']:,} hours "
                      f"({bench['estimated_total_days']:,} days) - lower bound.**", "", "Assumptions:"]
        lines += [f"- {item}" for item in bench["assumptions"]]
    else:
        lines += ["", "_No benchmark was run. Use `preflight --benchmark` for a time estimate._"]
    lines += ["", "## Warnings", ""] + ([f"- **{w}**" for w in report["warnings"]] or ["- none"])
    return "\n".join(lines) + "\n"
