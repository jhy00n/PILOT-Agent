from __future__ import annotations

import argparse
import logging
import os
import random
from pathlib import Path
from typing import Any, Dict, Optional

from dotenv import find_dotenv, load_dotenv

from runtime.optimizer import run_flow_task, run_optimization
from search.objectives import (
    OBJECTIVE_PRESET_IDS,
    ObjectiveProfile,
    build_objective_profile,
    get_objective_weights,
)
from surrogate.policy import resolve_selection_eval_config
from utils.cache import JsonPhaseCache, get_cumulative_hash
from utils.config import (
    clone_phase_params,
    describe_config_stack,
    load_config,
    load_config_layers,
    normalize_baseline_params,
    resolve_ablation_logging_context,
    resolve_config_path,
    sanitize_segment,
)
from utils.events import ExperimentEventLogger
from utils.logging import setup_logging
from utils.orfs import ORFSInterface
from utils.paths import (
    BASELINE_VARIANT,
    ExperimentPaths,
    allocate_trial_paths,
    ensure_local_dirs,
)
from utils.runner import IncrementalRunner
from utils.tracing import finish_weave, init_weave
from utils.wandb_logger import WandbLogger

__all__ = [
    "main",
    "run_flow_task",
    "run_optimization",
    "build_arg_parser",
    "_build_objective_profile",
    "_resolve_submitted_run_cap",
]

logger = logging.getLogger(__name__)


def _load_project_env() -> None:
    project_env = Path(__file__).resolve().parents[1] / ".env"
    if project_env.exists():
        load_dotenv(project_env, override=False)
        return
    discovered = find_dotenv(usecwd=True)
    if discovered:
        load_dotenv(discovered, override=False)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PILOT-Agent unified phase-structured PUCT runtime")
    parser.add_argument("--objective", type=str, choices=OBJECTIVE_PRESET_IDS, help="Named objective preset.")
    parser.add_argument("--weights", type=str, help="Manual weights (e.g., power=0.6,timing=0.3).")
    parser.add_argument("--constraints", type=str, help="Manual constraints (e.g., timing_max=0.45).")
    parser.add_argument("--tradeoff_desc", type=str, help="Custom trade-off description.")
    parser.add_argument(
        "--config",
        type=str,
        help="Single config path. Non-default configs are merged over src/config/default.yaml.",
    )
    parser.add_argument(
        "--runtime-config",
        type=str,
        help="Path to runtime knob config. Use with --benchmark-config for explicit layering.",
    )
    parser.add_argument(
        "--benchmark-config",
        type=str,
        help="Path to benchmark / experiment config layered over the runtime config.",
    )
    parser.add_argument("--method-id", type=str, default="baseline", help="Identifier for the optimization method variant.")
    parser.add_argument("--benchmark-id", type=str, help="Override benchmark identifier.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for reproducibility.")
    parser.add_argument("--iterations", type=int, help="Override max iterations from config.")
    parser.add_argument("--submitted-run-cap", type=int, help="Override submitted-run budget.")
    parser.add_argument("--parallel", type=int, help="Override parallel execution workers.")
    parser.add_argument("--flow-dir", type=str, help="Override ORFS flow directory.")
    parser.add_argument("--exp-id", type=str, help="Override experiment identifier / results directory.")
    parser.add_argument(
        "--debug-tuning-logs",
        action="store_true",
        help="Write equation-grounded tuning diagnostics to results/debug_diagnostics/*.json.",
    )
    return parser


def _load_cli_config(
    parser: argparse.ArgumentParser,
    args: Any,
    script_dir: str,
) -> tuple[Dict[str, Any], str]:
    if args.config and (args.runtime_config or args.benchmark_config):
        parser.error("--config cannot be combined with --runtime-config or --benchmark-config")

    if not args.runtime_config and not args.benchmark_config:
        config_path = resolve_config_path(args.config or "src/config/default.yaml", script_dir)
        return load_config(config_path), config_path

    runtime_config_path = resolve_config_path(args.runtime_config or "src/config/default.yaml", script_dir)
    config_layers = [runtime_config_path]
    if args.benchmark_config:
        config_layers.append(resolve_config_path(args.benchmark_config, script_dir))

    return load_config_layers(config_layers, include_defaults=False), describe_config_stack(config_layers)


def _derive_variant(args: Any, config: Dict[str, Any]) -> str:
    configured_variant = sanitize_segment(config.get("experiment_name"), "")
    return configured_variant or sanitize_segment(
        f"{args.platform}_{args.design}_{args.target or 'default'}",
        "default_variant",
    )


def _resolve_submitted_run_cap(
    cli_submitted_run_cap: Optional[int],
    cli_iterations: Optional[int],
    config: Dict[str, Any],
) -> int:
    if cli_submitted_run_cap is not None:
        return int(cli_submitted_run_cap)
    if cli_iterations is not None:
        return int(cli_iterations)
    if config.get("submitted_run_cap") is not None:
        return int(config["submitted_run_cap"])
    return int(config.get("max_iterations", 20))


def _resolve_flow_dirs(config: Dict[str, Any], script_dir: str, args: Any) -> tuple[str, str]:
    repo_root = str(Path(script_dir).resolve().parent)
    flow_dir = args.flow_dir or config.get("flow_dir") or os.getenv("FLOW_DIR") or "/OpenROAD-flow-scripts/flow"
    if not os.path.exists(flow_dir):
        logger.warning("ORFS flow directory not found at %s. Checking relative path...", flow_dir)
        candidate = os.path.join(repo_root, "OpenROAD-flow-scripts", "flow")
        if os.path.exists(candidate):
            flow_dir = candidate
    logger.info("Using ORFS flow directory: %s", flow_dir)

    config_sdc = config.get("base_sdc_file", "")
    if config_sdc and os.path.exists(config_sdc):
        base_sdc_path = config_sdc
        logger.info("Using explicitly configured Base SDC path: %s", base_sdc_path)
        return flow_dir, base_sdc_path

    if config_sdc:
        logger.warning("Configured base_sdc_file '%s' not found. Falling back to auto-detection.", config_sdc)
    config_mk_path = os.path.join(flow_dir, "designs", args.platform, args.design, "config.mk")
    base_sdc_name = "constraint.sdc"
    if os.path.exists(config_mk_path):
        with open(config_mk_path, "r") as handle:
            for line in handle:
                if "export SDC_FILE" not in line:
                    continue
                parts = line.strip().split("=")
                if len(parts) > 1:
                    base_sdc_name = os.path.basename(parts[1].strip())
                    break
    base_sdc_path = os.path.join(flow_dir, "designs", args.platform, args.design, base_sdc_name)
    logger.info("Base SDC path resolved to: %s", base_sdc_path)
    return flow_dir, base_sdc_path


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


def _build_objective_profile(args: Any, config: Dict[str, Any], refs: Dict[str, Optional[float]]) -> ObjectiveProfile:
    weights: Dict[str, float] = {}
    if getattr(args, "objective", None):
        logger.info("Using named objective preset from CLI: %s", args.objective)
        weights = get_objective_weights(args.objective)
    elif args.weights:
        logger.info("Using weights from CLI arguments: %s", args.weights)
        for pair in args.weights.split(","):
            if "=" not in pair:
                continue
            key, value = pair.split("=")
            weights[key] = float(value)
    else:
        logger.info("No explicit objective provided. Falling back to balanced utility.")
        weights = get_objective_weights("balance")

    if sum(weights.values()) <= 0:
        weights = {"power": 0.33, "timing": 0.33, "area": 0.33}

    constraints: Dict[str, Dict[str, float]] = {}
    if args.constraints:
        for pair in args.constraints.split(","):
            if "=" not in pair:
                continue
            key, value = pair.split("=")
            if "_max" in key:
                metric = key.replace("_max", "")
                bound_type = "max"
            elif "_min" in key:
                metric = key.replace("_min", "")
                bound_type = "min"
            else:
                metric = key
                bound_type = "max"
            constraints.setdefault(metric, {})[bound_type] = float(value)

    return build_objective_profile(
        weights=weights,
        constraints=constraints,
        tradeoff_description=args.tradeoff_desc or "Optimized for manual weights.",
        references=refs,
    )


def main(argv: Any = None) -> None:
    _load_project_env()
    setup_logging()
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    script_dir = str(Path(__file__).resolve().parent)
    config, config_path = _load_cli_config(parser, args, script_dir)
    args.config = config_path

    args.design = config.get("design", "aes")
    args.platform = config.get("platform", "asap7")
    args.submitted_run_cap = _resolve_submitted_run_cap(
        cli_submitted_run_cap=args.submitted_run_cap,
        cli_iterations=args.iterations,
        config=config,
    )
    args.iterations = args.submitted_run_cap
    args.parallel = args.parallel or config.get("parallel_runs", 1)
    args.target = config.get("target")
    args.benchmark = args.benchmark_id or f"{args.platform}/{args.design}/{config.get('experiment_name', 'default')}"

    random.seed(args.seed)
    try:
        import numpy as np  # type: ignore[import-not-found]

        np.random.seed(args.seed)  # type: ignore[attr-defined]
    except Exception:
        pass

    flow_dir, base_sdc_path = _resolve_flow_dirs(config, script_dir, args)
    variant_root = sanitize_segment(args.exp_id, "") if args.exp_id else None
    if variant_root:
        local_dir = Path("results") / args.platform / args.design / variant_root
        exp_paths = ExperimentPaths(
            experiment_dir=variant_root,
            local_dir=local_dir,
            cache_db_path=local_dir / "phase_cache.json",
            trial_num=0,
        )
    else:
        exp_paths = allocate_trial_paths(
            _derive_variant(args, config),
            args.platform,
            args.design,
            flow_dir,
            local_root="results",
        )
        variant_root = exp_paths.experiment_dir
    ensure_local_dirs(exp_paths)
    args.exp_id = variant_root

    cache_enabled = bool(config.get("execution", {}).get("cache_enabled", True))
    baseline_cache_dir = exp_paths.local_dir.parent / BASELINE_VARIANT
    baseline_cache_dir.mkdir(parents=True, exist_ok=True)
    baseline_cache = JsonPhaseCache(str(baseline_cache_dir / "phase_cache.json"))

    orfs = ORFSInterface(flow_dir, args.platform, args.design, base_sdc_path)
    flow_phases = _build_flow_phases(config)
    baseline_runner = IncrementalRunner(orfs, baseline_cache, flow_phases)
    baseline_params = normalize_baseline_params(flow_phases, config.get("baseline_parameters"))

    logger.info(
        "=== Starting Experiment: %s (Target: %s) ===",
        variant_root,
        args.target or ("args_weights" if args.weights else "default_weights"),
    )

    default_params = clone_phase_params(baseline_params)
    final_phase_idx = max(flow_phases)
    final_phase_name = flow_phases[final_phase_idx]
    baseline_hash = get_cumulative_hash(default_params, final_phase_idx)
    baseline_metrics: Optional[Dict[str, Optional[float]]] = None
    cached_baseline = baseline_cache.get_cached_result(f"{final_phase_idx}_{final_phase_name}", baseline_hash)
    if cached_baseline and isinstance(cached_baseline.get("metrics"), dict):
        baseline_metrics = dict(cached_baseline["metrics"])
        success = "effective_clock_period" in baseline_metrics
        if success:
            logger.info("Using cached shared baseline metrics.")
        else:
            logger.info("Cached shared baseline is incomplete. Re-running baseline flow.")
    else:
        success = False

    if not success:
        success, baseline_metrics, _ = baseline_runner.run_flow("0", default_params, BASELINE_VARIANT)

    if not success or not baseline_metrics or "effective_clock_period" not in baseline_metrics:
        logger.error("Baseline run failed. Cannot proceed.")
        return

    refs = {
        "power": baseline_metrics.get("power"),
        "timing": baseline_metrics.get("effective_clock_period"),
        "area": baseline_metrics.get("area"),
    }
    objective_profile = _build_objective_profile(args, config, refs)

    results_dir = exp_paths.local_dir
    diagnostics_cfg = dict(config.get("diagnostics", {}) or {})
    event_logger = ExperimentEventLogger(
        exp_id=variant_root,
        method_id=args.method_id,
        benchmark_id=args.benchmark,
        seed=args.seed,
        output_dir=results_dir,
        debug_diagnostics=bool(args.debug_tuning_logs or diagnostics_cfg.get("debug_tuning_logs", False)),
    )
    wandb_cfg = dict(config.get("wandb", {}) or {})
    selection_eval_cfg = resolve_selection_eval_config(config)
    normalization_cfg = dict(config.get("normalization", {}) or {})
    ablation_cfg = resolve_ablation_logging_context(config)
    wandb_logger = WandbLogger(
        enabled=bool(wandb_cfg.get("enabled", True)),
        project=str(wandb_cfg.get("project", "pilot-agent")),
        entity=wandb_cfg.get("entity"),
        run_dir=str(wandb_cfg.get("dir", "results/wandb")),
        run_name=f"{variant_root}_seed{args.seed}",
        config={
            "exp_id": variant_root,
            "method_id": args.method_id,
            "benchmark_id": args.benchmark,
            "platform": args.platform,
            "design": args.design,
            "seed": args.seed,
            "parallel": args.parallel,
            "submitted_run_cap": args.submitted_run_cap,
            "objective": args.objective or "balance",
            **ablation_cfg,
            "triage_posterior_samples": selection_eval_cfg.get("posterior_samples"),
            "triage_lambda_cov_audit": selection_eval_cfg.get("lambda_cov_audit"),
            "triage_delta_hv_normalizer": selection_eval_cfg.get("delta_hv_normalizer"),
            "triage_coverage_mode": selection_eval_cfg.get("coverage_mode"),
            "triage_uncertainty_mode": selection_eval_cfg.get("uncertainty_mode"),
            "normalization_hv_anchor_mode": normalization_cfg.get(
                "hv_anchor_mode",
                normalization_cfg.get("anchor_mode"),
            ),
        },
        tags=[args.platform, args.design, args.method_id],
    )
    init_weave(
        enabled=bool(os.getenv("WEAVE_ENABLED", "1").strip().lower() not in {"0", "false", "no"}),
        project=os.getenv("WEAVE_PROJECT") or str(wandb_cfg.get("project", "pilot-agent")),
        entity=os.getenv("WEAVE_ENTITY") or wandb_cfg.get("entity"),
    )
    wandb_logger.start()
    if baseline_metrics:
        wandb_logger.log_iteration(
            {
                "iter_idx": -1,
                "batch_idx": -1,
                "selected_leaf_hash": "baseline",
                "surrogate_decision": "baseline",
                "orfs_executed": True,
                "orfs_status": "baseline",
            },
            None,
            metrics=baseline_metrics,
        )
    try:
        run_optimization(
            variant_root,
            args,
            config,
            objective_profile,
            flow_dir,
            base_sdc_path,
            flow_phases,
            baseline_params,
            baseline_metrics,
            event_logger,
            results_dir=results_dir,
            cache_db_path=str(exp_paths.cache_db_path),
            cache_enabled=cache_enabled,
            wandb_logger=wandb_logger,
        )
    finally:
        wandb_logger.finish()
        finish_weave()
        event_logger.close()


if __name__ == "__main__":
    main()
