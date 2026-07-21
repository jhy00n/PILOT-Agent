from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict

from runtime.optimizer import run_optimization
from search.objectives import (
    OBJECTIVE_PRESET_IDS,
    ObjectiveProfile,
    build_objective_profile,
    get_objective_weights,
)
from utils.config import (
    load_config,
    normalize_baseline_params,
    resolve_config_path,
    sanitize_segment,
)
from utils.logging import setup_logging
from utils.paths import ExperimentPaths, allocate_trial_paths, ensure_local_dirs
from utils.wandb_logger import WandbLogger

logger = logging.getLogger(__name__)


FAIR_COMPARISON_CONTRACT = "pilot_aligned_orfs_llm_only"
DEFAULT_METHOD_ID = "orfs-agent-benchmark"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ORFS-Agent benchmark entrypoint for fair comparison against PILOT-Agent."
    )
    parser.add_argument("--objective", type=str, choices=OBJECTIVE_PRESET_IDS, help="Named objective preset.")
    parser.add_argument("--weights", type=str, help="Manual weights (e.g., power=0.6,timing=0.3).")
    parser.add_argument("--constraints", type=str, help="Manual constraints (e.g., timing_max=0.45).")
    parser.add_argument("--tradeoff-desc", type=str, help="Custom trade-off description.")
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Benchmark config path relative to this directory or absolute path.",
    )
    parser.add_argument(
        "--method-id",
        type=str,
        default=DEFAULT_METHOD_ID,
        help="Method identifier for manifests and downstream aggregation.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--iterations", type=int, help="Override max iterations from config.")
    parser.add_argument("--parallel", type=int, help="Override parallel runs from config.")
    parser.add_argument("--exp-id", type=str, help="Override experiment directory name.")
    parser.add_argument(
        "--prompt-profile",
        type=str,
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--comparison-mode",
        type=str,
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--scoring-mode",
        type=str,
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Use deterministic mock ORFS metrics instead of invoking OpenROAD. Intended for smoke validation.",
    )
    parser.add_argument(
        "--write-manifest-only",
        action="store_true",
        help="Only materialize benchmark manifest and directories without running search.",
    )
    return parser


def _derive_experiment_name(config: Dict[str, Any], method_id: str) -> str:
    experiment_name = sanitize_segment(config.get("experiment_name"), "orfs_agent_benchmark")
    return sanitize_segment(f"{experiment_name}_{method_id}", "orfs_agent_benchmark")


def _resolve_paths(args: Any, config: Dict[str, Any], script_dir: Path) -> ExperimentPaths:
    flow_dir = config.get("flow_dir", "/OpenROAD-flow-scripts/flow")
    platform = config.get("platform", "unknown")
    design = config.get("design", "unknown")
    if args.exp_id:
        local_dir = script_dir / "results" / platform / design / sanitize_segment(args.exp_id, "manual_exp")
        return ExperimentPaths(
            experiment_dir=local_dir.name,
            local_dir=local_dir,
            cache_db_path=local_dir / "phase_cache.json",
            trial_num=0,
        )
    return allocate_trial_paths(
        _derive_experiment_name(config, args.method_id),
        platform,
        design,
        flow_dir,
        local_root=script_dir / "results",
    )


def _resolve_flow_dirs(config: Dict[str, Any]) -> tuple[str, str]:
    flow_dir = str(config.get("flow_dir", "/OpenROAD-flow-scripts/flow"))
    config_sdc = str(config.get("base_sdc_file", ""))
    if config_sdc and Path(config_sdc).exists():
        return flow_dir, config_sdc

    design = str(config.get("design", "unknown"))
    platform = str(config.get("platform", "unknown"))
    config_mk = Path(flow_dir) / "designs" / platform / design / "config.mk"
    sdc_name = "constraint.sdc"
    if config_mk.exists():
        for line in config_mk.read_text(encoding="utf-8").splitlines():
            if "export SDC_FILE" not in line:
                continue
            parts = line.split("=", 1)
            if len(parts) == 2:
                sdc_name = Path(parts[1].strip()).name
                break
    return flow_dir, str(Path(flow_dir) / "designs" / platform / design / sdc_name)


def _build_flow_phases(config: Dict[str, Any]) -> Dict[int, str]:
    configured = config.get("flow_phases")
    if configured:
        return dict(sorted({int(key): value for key, value in configured.items()}.items()))
    return {
        1: "synth",
        2: "floorplan",
        3: "place",
        4: "cts",
        5: "route",
        6: "finish",
    }


def _build_objective_profile(args: Any) -> ObjectiveProfile:
    weights: Dict[str, float] = {}
    if args.objective:
        weights = get_objective_weights(args.objective)
    elif args.weights:
        for pair in args.weights.split(","):
            if "=" not in pair:
                continue
            key, value = pair.split("=", 1)
            weights[key.strip()] = float(value)
    else:
        weights = get_objective_weights("balance")

    if sum(weights.values()) <= 0:
        weights = {"power": 1.0 / 3.0, "timing": 1.0 / 3.0, "area": 1.0 / 3.0}

    constraints: Dict[str, Dict[str, float]] = {}
    if args.constraints:
        for pair in args.constraints.split(","):
            if "=" not in pair:
                continue
            key, value = pair.split("=", 1)
            bound_type = "max"
            metric = key.strip()
            if metric.endswith("_max"):
                metric = metric[: -len("_max")]
            elif metric.endswith("_min"):
                metric = metric[: -len("_min")]
                bound_type = "min"
            constraints.setdefault(metric, {})[bound_type] = float(value)

    return build_objective_profile(
        weights=weights,
        constraints=constraints,
        tradeoff_description=args.tradeoff_desc or "PILOT-aligned weighted power/effective_clock_period/area objective.",
        references={},
    )


def main(argv: Any = None) -> None:
    args = build_arg_parser().parse_args(argv)
    script_dir = Path(__file__).resolve().parent
    setup_logging(log_dir=str(script_dir / "logs"), log_file="orfs_agent_benchmark.log")

    if args.prompt_profile is not None:
        logger.warning(
            "Ignoring deprecated --prompt-profile=%s. The benchmark now runs a single fair-comparison contract.",
            args.prompt_profile,
        )
    if args.comparison_mode is not None:
        logger.warning(
            "Ignoring deprecated --comparison-mode=%s. The benchmark now runs a single fair-comparison contract.",
            args.comparison_mode,
        )
    if args.scoring_mode is not None:
        logger.warning(
            "Ignoring deprecated --scoring-mode=%s. The benchmark now runs a single fair-comparison contract.",
            args.scoring_mode,
        )

    config_path = resolve_config_path(args.config, str(script_dir))
    config = load_config(config_path)

    if args.iterations is not None:
        config["max_iterations"] = int(args.iterations)
    if args.parallel is not None:
        config["parallel_runs"] = int(args.parallel)

    exp_paths = _resolve_paths(args, config, script_dir)
    ensure_local_dirs(exp_paths)
    flow_dir, base_sdc_path = _resolve_flow_dirs(config)
    flow_phases = _build_flow_phases(config)
    baseline_params = normalize_baseline_params(flow_phases, config.get("baseline_parameters"))
    objective_profile = _build_objective_profile(args)
    benchmark_id = f"{config.get('platform')}/{config.get('design')}/{config.get('experiment_name', 'default')}"
    objective_mode = args.objective or "balance"
    args.objective = objective_mode

    wandb_cfg = dict(config.get("wandb", {}) or {})
    wandb_logger = WandbLogger(
        enabled=bool(wandb_cfg.get("enabled", True)),
        project=str(wandb_cfg.get("project", "pilot-agent")),
        entity=wandb_cfg.get("entity"),
        run_dir=str(wandb_cfg.get("dir", "results/wandb")),
        run_name=f"{exp_paths.experiment_dir}_seed{args.seed}",
        config={
            "exp_id": exp_paths.experiment_dir,
            "method_id": args.method_id,
            "benchmark_contract": FAIR_COMPARISON_CONTRACT,
            "benchmark_id": benchmark_id,
            "platform": config.get("platform"),
            "design": config.get("design"),
            "seed": args.seed,
            "parallel": config.get("parallel_runs"),
            "submitted_run_cap": config.get("max_iterations"),
            "objective": objective_mode,
        },
        tags=[
            str(config.get("platform")),
            str(config.get("design")),
            str(args.method_id),
        ],
    )

    manifest = {
        "entrypoint": str(script_dir / "main.py"),
        "config_path": config_path,
        "method_id": args.method_id,
        "benchmark_contract": FAIR_COMPARISON_CONTRACT,
        "seed": args.seed,
        "platform": config.get("platform"),
        "design": config.get("design"),
        "flow_dir": flow_dir,
        "base_sdc_file": base_sdc_path,
        "max_iterations": config.get("max_iterations"),
        "parallel_runs": config.get("parallel_runs"),
        "experiment_dir": exp_paths.experiment_dir,
        "local_dir": str(exp_paths.local_dir),
        "cache_db_path": str(exp_paths.cache_db_path),
        "benchmark_id": benchmark_id,
        "objective": {
            "mode": objective_mode,
            "weights": objective_profile.raw_weights or objective_profile.priorities,
            "constraints": objective_profile.constraints,
            "tradeoff_description": objective_profile.tradeoff_description,
            "optimized_metrics": ["power", "effective_clock_period", "area"],
        },
        "llm_contract": {
            "client_impl": "pilot_aligned_chat_json",
            "prompt_style": "neutral_history_only",
        },
        "orfs_runtime_contract": {
            "runner_impl": "pilot_aligned_incremental_runner",
            "optimized_metrics": ["power", "effective_clock_period", "area"],
        },
        "baseline_parameters": baseline_params,
        "status": "manifest_only" if args.write_manifest_only else "scaffold_ready",
    }

    output_path = exp_paths.local_dir / "benchmark_manifest.json"
    output_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if args.write_manifest_only:
        print(str(output_path))
        return

    wandb_logger.start()
    try:
        try:
            results = run_optimization(
                args=args,
                config=config,
                config_path=config_path,
                exp_paths=exp_paths,
                method_id=args.method_id,
                benchmark_id=benchmark_id,
                flow_dir=flow_dir,
                base_sdc_path=base_sdc_path,
                baseline_params=baseline_params,
                objective_profile=objective_profile,
                wandb_logger=wandb_logger,
            )
        except BaseException as exc:
            manifest["status"] = "failed"
            manifest["error"] = f"{type(exc).__name__}: {exc}"
            external_summary_path = exp_paths.local_dir / "external_summary.json"
            if external_summary_path.exists():
                manifest["external_summary"] = json.loads(external_summary_path.read_text(encoding="utf-8"))
            output_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            raise
    finally:
        wandb_logger.finish()

    manifest["status"] = "completed"
    manifest["external_summary"] = results["external_summary"]
    output_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Benchmark run finished. Summary written to %s", exp_paths.local_dir / "external_summary.json")
    print(str(exp_paths.local_dir / "external_summary.json"))


if __name__ == "__main__":
    main()
