"""Command-line interface.

    python -m aml_pipeline validate-data --config configs/research.yaml
    python -m aml_pipeline preflight     --config configs/research.yaml [--benchmark]
    python -m aml_pipeline run           --config configs/research.yaml --yes
    python -m aml_pipeline resume        --config configs/research.yaml
    python -m aml_pipeline status        --config configs/research.yaml
    python -m aml_pipeline report        --config configs/research.yaml
    python -m aml_pipeline export-predictions --config ... --repeat 1 --fold 1 --feature-set graph \
                                              --imbalance smote --learner lightgbm
    python -m aml_pipeline make-fixture  --config configs/smoke_test.yaml
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

from aml_pipeline.config import ConfigError, load_config
from aml_pipeline.reproducibility import get_logger, setup_logging

log = get_logger("cli")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aml_pipeline", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name: str, help_text: str) -> argparse.ArgumentParser:
        command = sub.add_parser(name, help=help_text)
        command.add_argument("--config", required=True, help="Path to the YAML configuration file.")
        return command

    add("validate-data", "Validate the raw dataset files against the schema and the proposal's reference statistics.")
    fixture = add("make-fixture", "Generate the synthetic smoke-test fixture (smoke profile only).")
    fixture.add_argument("--force", action="store_true", help="Regenerate even if the fixture files exist.")
    preflight = add("preflight", "Report workload, memory, disk and (optionally) a benchmarked time estimate.")
    preflight.add_argument("--benchmark", action="store_true", help="Measure real costs on the dataset and extrapolate.")
    preflight.add_argument("--benchmark-rows", type=int, default=200_000, help="Rows used for the learner benchmark.")
    for name, help_text in (("run", "Run the experiment (all stages by default)."),
                            ("resume", "Resume an interrupted run; completed units are skipped.")):
        command = add(name, help_text)
        command.add_argument("--stages", nargs="+", default=None,
                             help="Subset of: main stacking selection ablation explain report (default: all).")
        command.add_argument("--max-units", type=int, default=None,
                             help="Stop after computing this many units (time-boxed execution).")
        command.add_argument("--retry-failed", action="store_true", help="Recompute units recorded as failed.")
        command.add_argument("--allow-provisional", action="store_true",
                             help="Allow ablation/explanation although the main grid is incomplete (results are provisional).")
        if name == "run":
            command.add_argument("--yes", action="store_true",
                                 help="Confirm starting the full-research workload (required for the research profile).")
    add("status", "Print the completion state of every expected unit.")
    add("report", "Regenerate tables, statistics, figures and the Markdown report from saved checkpoints.")
    export = add("export-predictions", "Export the stored predictions of one completed unit to Parquet.")
    export.add_argument("--repeat", type=int, required=True)
    export.add_argument("--fold", type=int, required=True)
    export.add_argument("--feature-set", required=True)
    export.add_argument("--imbalance", required=True)
    export.add_argument("--learner", required=True)
    export.add_argument("--out", default=None, help="Output directory (default: results/predictions).")
    return parser


def _configure_threads(cfg) -> None:
    threads = str(int(cfg.get("compute.numba_threads")))
    os.environ.setdefault("NUMBA_NUM_THREADS", threads)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    _configure_threads(cfg)
    log_path = setup_logging(cfg.logs_dir, cfg.profile, args.command.replace("-", "_"))
    log.info("Command '%s' | profile '%s' | config %s | log %s", args.command, cfg.profile, cfg.config_path, log_path)
    if cfg.is_smoke:
        log.warning("SMOKE-TEST PROFILE: outputs are engineering checks on a synthetic fixture, never research results.")
    try:
        return _dispatch(args, cfg)
    except KeyboardInterrupt:
        log.warning("Interrupted. Completed units are checkpointed; continue with the `resume` command.")
        return 130


def _dispatch(args: argparse.Namespace, cfg) -> int:
    from aml_pipeline.fixtures import ensure_fixture, generate_fixture

    if args.command == "make-fixture":
        result = generate_fixture(cfg, force=args.force)
        log.info("Fixture: %s", result)
        return 0
    ensure_fixture(cfg)

    if args.command == "validate-data":
        from aml_pipeline.data_validation import validate_dataset

        report = validate_dataset(cfg)
        for check in report["checks"]:
            log.info("[%s] %s - %s", check["status"].upper(), check["check"], check["detail"])
        for row in report.get("expected_vs_actual", []):
            log.info("expected vs actual | %s: expected=%s actual=%s match=%s", row["statistic"], row["expected"],
                     row["actual"], row["match"])
        log.info("VALIDATION STATUS: %s", report["status"].upper())
        return 1 if report["status"] == "fail" else 0

    if args.command == "preflight":
        from aml_pipeline.preflight import render, run_preflight

        report = run_preflight(cfg, do_benchmark=args.benchmark, benchmark_rows=args.benchmark_rows)
        print(render(report))
        return 0

    if args.command in ("run", "resume"):
        from aml_pipeline.pipeline import STAGES, run_pipeline

        manifest = cfg.results_dir / "run_manifest.json"
        if args.command == "resume" and not manifest.exists():
            log.error("Nothing to resume: %s does not exist. Start with the `run` command.", manifest)
            return 2
        if args.command == "run" and cfg.profile == "research" and not args.yes:
            from aml_pipeline.preflight import run_preflight

            report = run_preflight(cfg, write=False)   # do not overwrite a stored (benchmarked) preflight report
            work = report["workload"]
            log.warning("The full-research configuration implies %s model fits in the main grid, %s resampling "
                        "operations and %s graphs. This is expected to take weeks to months on a single workstation "
                        "(run `preflight --benchmark` for a measured estimate).",
                        f"{work['model_fits_main_grid']:,}", f"{work['resampling_operations_main']:,}",
                        work["graphs_main"])
            for warning in report["warnings"]:
                log.warning("PREFLIGHT: %s", warning)
            log.error("Not started. Re-run with --yes to confirm (the run is resumable; --max-units N time-boxes it).")
            return 2
        from aml_pipeline.reproducibility import keep_system_awake

        stages = list(args.stages) if args.stages else list(STAGES)
        with keep_system_awake(bool(cfg.get("compute.prevent_sleep", True))) as awake:
            if awake:
                log.info("Windows sleep is suppressed while this command runs (compute.prevent_sleep). "
                         "Closing the laptop lid may still put it to sleep.")
            summary = run_pipeline(cfg, stages, command=args.command, max_units=args.max_units,
                                   retry_failed=args.retry_failed, allow_provisional=args.allow_provisional)
        log.info("Pipeline status: %s (units computed in this invocation: %d)", summary["status"],
                 summary["units_computed"])
        if "report" in summary:
            _print_status(summary["report"])
        return 0

    from aml_pipeline.nested_cv import Experiment

    exp = Experiment(cfg)
    if args.command == "report":
        from aml_pipeline.reporting import generate_report

        _print_status(generate_report(exp))
        log.info("Report: %s", cfg.results_dir / "report" / "report.md")
        return 0
    if args.command == "status":
        from aml_pipeline.pipeline import completion_table, select_configurations, stacking_imbalance_strategies

        strategies = stacking_imbalance_strategies(exp)[0] if cfg.stacking_enabled else None
        selection = select_configurations(exp, completion_table(exp, None, strategies))
        table = completion_table(exp, selection, strategies)
        print(table.groupby(["stage", "state"]).size().unstack(fill_value=0).to_string())
        print(f"\nSelection status: {selection['status']}")
        from aml_pipeline.pipeline import progress_estimate

        progress = progress_estimate(exp, table)
        print(f"\nProgress: {progress['n_complete']} of {progress['n_complete'] + progress['n_remaining']} listed units "
              f"complete; compute so far {progress['compute_hours_done']} h.")
        print(f"Estimated remaining compute: ~{progress['estimated_hours_remaining']} h"
              + (f" + {progress['n_without_estimate']} unit(s) with no comparable timing yet"
                 if progress["n_without_estimate"] else "")
              + f"  ({progress['note']})")
        failed = table[table["state"] == "failed"]
        if len(failed):
            print("\nFailed units:")
            print(failed[["fold_tag", "feature_set", "imbalance", "learner", "error"]].to_string(index=False))
        return 0
    if args.command == "export-predictions":
        return _export_predictions(exp, args)
    return 2


def _print_status(status: dict[str, Any]) -> None:
    log.info("Units: %s of %d expected | selection: %s | official research result: %s", status["unit_states"],
             status["n_units_expected"], status["selection_status"], status["official_research_result"])


def _export_predictions(exp, args: argparse.Namespace) -> int:
    import pandas as pd

    from aml_pipeline.config import fold_tag
    from aml_pipeline.reproducibility import atomic_write_parquet

    tag = fold_tag(args.repeat, args.fold)
    unit = exp.load_unit(tag, args.feature_set, args.imbalance, args.learner)
    if unit is None or unit.get("status") != "complete":
        log.error("Unit %s/%s/%s/%s is not complete.", tag, args.feature_set, args.imbalance, args.learner)
        return 1
    predictions = exp.load_predictions(tag, args.feature_set, args.imbalance, args.learner)
    threshold = unit["threshold"]["threshold"]
    out_dir = Path(args.out) if args.out else exp.cfg.results_dir / "predictions"
    stem = f"{tag}__{args.feature_set}__{args.imbalance}__{args.learner}"
    test = pd.DataFrame({"row_id": predictions["test_row_id"], "is_laundering": predictions["test_y"],
                         "score": predictions["test_score"],
                         "predicted_positive": predictions["test_score"] >= threshold})
    test["partition"], test["threshold"], test["run_profile"] = "outer_test", threshold, exp.cfg.profile
    oof = pd.DataFrame({"row_id": predictions["oof_row_id"], "is_laundering": predictions["oof_y"],
                        "score": predictions["oof_score"], "inner_fold": predictions["oof_inner_fold"]})
    oof["partition"], oof["run_profile"] = "inner_out_of_fold", exp.cfg.profile
    atomic_write_parquet(out_dir / f"{stem}__outer_test.parquet", test)
    atomic_write_parquet(out_dir / f"{stem}__inner_oof.parquet", oof)
    log.info("Wrote %s and the matching inner out-of-fold file to %s", f"{stem}__outer_test.parquet", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
