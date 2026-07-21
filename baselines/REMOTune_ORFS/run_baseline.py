"""Unified launcher for the ORFS baselines (REMOTune / MOTPE / PTPT-MESMO)
under the PILOT-Agent "same view".

All three consume the identical PILOT search space (``space_loader``), evaluate
through the identical PILOT ORFS path (``EvalBackend`` -> ``pilot_bridge``), and
write a per-run ``eval_log.jsonl`` that ``view_eval.py`` scores with the same
HV / clean-feasible definitions the paper uses.

Example:
    python3.11 run_baseline.py --method remotune \
        --benchmark-config ../../src/config/asap7_aes.yaml \
        --default-config   ../../src/config/default.yaml \
        --flow-dir ../../OpenROAD-flow-scripts/flow \
        --pilot-src ../../src \
        --exp-root results --seed 0 --budget 128 --parallel 4
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OPT_DIR = os.path.join(HERE, "opt")
# Order matters: REMOTune's ``opt/utils`` must win over any other ``utils``.
sys.path.insert(0, HERE)          # for ``dev.openroad`` (module-level import in algos)
sys.path.insert(0, OPT_DIR)       # for ``utils.utils`` / ``utils.ptpt``

from common.space_loader import load_search_space   # noqa: E402
from common.eval_backend import EvalBackend          # noqa: E402


def seed_everything(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch
        torch.manual_seed(seed)
    except Exception:
        pass


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--method", required=True, choices=["remotune", "motpe", "ptpt"])
    p.add_argument("--benchmark-config", required=True)
    p.add_argument("--default-config", required=True)
    p.add_argument("--flow-dir", required=True)
    p.add_argument("--pilot-src", required=True)
    p.add_argument("--exp-root", default=os.path.join(HERE, "results"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--budget", type=int, default=128)
    p.add_argument("--parallel", type=int, default=4)
    p.add_argument("--ninit", type=int, default=16)
    p.add_argument("--refpoint", type=float, default=150.0)
    p.add_argument("--timeout-minutes", type=int, default=90)
    # PTPT/MESMO acquisition-search budget (cheap surrogate optimization, no ORFS).
    # MESMO defaults (1024/1024) are heavy on an 11-D GP; smaller keeps it
    # tractable without touching the number of real ORFS evaluations.
    p.add_argument("--nsga-iters", type=int, default=200)
    p.add_argument("--newton-iters", type=int, default=100)
    p.add_argument("--nsga-samples", type=int, default=1)
    p.add_argument("--shared-cache", action="store_true",
                   help="Share the ORFS phase cache across all methods/seeds "
                        "of this platform/design (recommended: isolates search "
                        "quality from caching).")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    seed_everything(args.seed)

    space = load_search_space(
        args.benchmark_config, args.default_config, flow_dir_override=args.flow_dir
    )
    tag = f"{args.method}_{space.platform}_{space.design}_seed{args.seed}"
    # <exp-root>/<method>/<platform>/<design>/<exp-id>; ORFS artifacts land in
    # flow/<logs|results|reports|objects>/<platform>/<design>/<method>/<exp-id>/run_<id>.
    exp_dir = os.path.join(
        os.path.abspath(args.exp_root), args.method, space.platform, space.design, tag
    )
    orfs_variant = f"{args.method}/{tag}"

    if args.shared_cache:
        cache_db = os.path.join(os.path.abspath(args.exp_root), "cache",
                                f"{space.platform}_{space.design}", "phase_cache.json")
    else:
        cache_db = os.path.join(exp_dir, "phase_cache.json")

    # Reuse PILOT's shared baseline phase cache: the baseline parameters hash
    # identically (verified), so seeding these entries turns the off-budget
    # baseline normalization run into cache hits instead of a fresh full flow.
    pilot_baseline_cache = os.path.join(
        os.path.abspath(args.exp_root), space.platform, space.design,
        "baseline", "phase_cache.json",
    )
    if os.path.exists(pilot_baseline_cache):
        try:
            with open(pilot_baseline_cache) as handle:
                pilot_entries = json.load(handle)
            merged: dict = {}
            if os.path.exists(cache_db):
                with open(cache_db) as handle:
                    merged = json.load(handle)
            missing = {k: v for k, v in pilot_entries.items() if k not in merged}
            if missing:
                merged.update(missing)
                os.makedirs(os.path.dirname(cache_db), exist_ok=True)
                with open(cache_db, "w") as handle:
                    json.dump(merged, handle, indent=2)
                print(f"[{tag}] seeded {len(missing)} baseline phase-cache entries "
                      f"from {pilot_baseline_cache}")
        except (OSError, ValueError) as exc:
            print(f"[{tag}] baseline cache seeding skipped: {exc}")

    run_eval_script = os.path.join(HERE, "pilot_bridge", "run_eval.py")
    backend = EvalBackend(
        space, exp_dir=exp_dir, pilot_src=args.pilot_src,
        run_eval_script=run_eval_script, cache_db=cache_db,
        budget=args.budget, method=args.method, seed=args.seed,
        timeout_minutes=args.timeout_minutes, orfs_variant=orfs_variant,
    )

    print(f"[{tag}] n_dims={space.n_dims} params={space.names}")
    print(f"[{tag}] initializing baseline normalization ...")
    base = backend.init_baseline()
    print(f"[{tag}] baseline metrics: power={base.get('power')} "
          f"ecp={base.get('effective_clock_period')} area={base.get('area')} "
          f"success={base.get('success')}")

    names, types, ranges = space.names, space.types, space.ranges
    n_dims, n_objs = space.n_dims, 3

    if args.method == "remotune":
        from remoroad import Morbo  # noqa: E402
        regions = 4
        batch = max(1, args.parallel)
        init_per_region = max(1, args.ninit // regions)
        used_init = init_per_region * regions
        steps = max(1, (args.budget - used_init + regions * batch - 1) // (regions * batch))
        model = Morbo(
            n_dims, n_objs, names, types, ranges, backend.evaluate,
            refpoint=args.refpoint, weights=[1.0 / n_objs] * n_objs,
            nInit=init_per_region, batchSize=batch, nJobs=args.parallel,
        )
        print(f"[{tag}] REMOTune: regions={regions} init/region={init_per_region} "
              f"batch={batch} steps={steps} (target budget={args.budget})")
        model.optimize(steps=steps, regions=regions, verbose=True)

    elif args.method == "motpe":
        from tperoad import MOTPE  # noqa: E402
        model = MOTPE(n_dims, n_objs, names, types, ranges, backend.evaluate, nInit=args.ninit)
        print(f"[{tag}] MOTPE: n_startup={args.ninit} n_trials={args.budget}")
        model.optimize(steps=args.budget, timeout=None)

    elif args.method == "ptpt":
        from ptpt import MESMO  # noqa: E402
        steps = max(1, args.budget - args.ninit)
        model = MESMO(
            n_dims, n_objs, names, types, ranges, backend.evaluate,
            refpoint=args.refpoint, nInit=args.ninit,
            samplesNSGA=args.nsga_samples, itersNSGA=args.nsga_iters,
            iterNewton=args.newton_iters,
        )
        print(f"[{tag}] PTPT-MESMO: nInit={args.ninit} steps={steps}")
        model.optimize(steps=steps, timeout=None)

    print(f"[{tag}] DONE. real runs logged: {backend.n_done()} "
          f"(log: {backend.log_path})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
