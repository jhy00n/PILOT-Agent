
import os
import logging
import time
from typing import Any, Dict, List, Optional, Tuple

from utils.paths import format_run_variant
from utils.cache import PhaseCache, get_cumulative_hash
from utils.orfs import ORFSInterface
from utils.tracing import drop_self, summarize_orfs_result, weave

logger = logging.getLogger(__name__)


class IncrementalRunner:
    def __init__(
        self,
        orfs_interface: ORFSInterface,
        phase_db: PhaseCache,
        flow_phases: Dict[int, str],
    ) -> None:
        self.orfs: ORFSInterface = orfs_interface
        self.phase_db: PhaseCache = phase_db
        self.flow_phases: Dict[int, str] = flow_phases # dict {1: 'synthesis', ...}
        self.last_run_stats: Dict[str, Any] = {}

    def _copy_artifacts(self, src_dir: str, dest_dir: str) -> None:
        """
        Symlinks all files from src_dir to dest_dir to avoid copying large files.
        """
        if not os.path.isdir(src_dir):
            logger.warning("Cached artifact directory is missing or invalid: %s", src_dir)
            return
        if not os.path.exists(dest_dir):
            os.makedirs(dest_dir)
            
        if os.path.abspath(src_dir) == os.path.abspath(dest_dir):
            logger.info(f"Source and destination are the same ({src_dir}). Skipping copy.")
            return
        
        for item in os.listdir(src_dir):
            s: str = os.path.join(src_dir, item)
            d: str = os.path.join(dest_dir, item)
            
            # Remove existing file/link if it exists
            if os.path.lexists(d):
                os.remove(d)
                
            if os.path.isfile(s):
                # Create absolute symlink
                os.symlink(os.path.abspath(s), d)

    def _invalidate_cache_entry(self, phase_key: str, cumulative_hash: str) -> None:
        delete_cached_result = getattr(self.phase_db, "delete_cached_result", None)
        if callable(delete_cached_result):
            delete_cached_result(phase_key, cumulative_hash)

    @weave.op(
        name="runner.incremental_run",
        postprocess_inputs=drop_self,
        postprocess_output=lambda result: summarize_orfs_result(
            success=result[0],
            metrics=result[1],
            faulty_phase=result[2],
            wall_time=None,
            cache_hit=None,
        ),
    )
    def run_flow(
        self,
        run_name: str,
        params_by_phase: Dict[int, Dict[str, Any]],
        experiment_dir: str,
    ) -> Tuple[bool, Dict[str, Optional[float]], Optional[str]]:
        """
        Executes the flow incrementally.
        params_by_phase: dict {1: {params}, 2: {params}, ...}
        """
        # 1. Identify valid cache prefix
        start_phase: int = 1
        cached_result_path: Optional[str] = None

        sorted_phases = sorted(self.flow_phases.keys())
        final_metrics: Dict[str, Optional[float]] = {}
        cache_hits: int = 0
        cache_misses: int = 0
        cache_hit_phases: List[int] = []
        phase_runtime_s: Dict[int, float] = {}
        failure_reason: Optional[str] = None
        
        for phase_idx in sorted_phases:
            phase_name = self.flow_phases[phase_idx]
            phase_key = f"{phase_idx}_{phase_name}"
            cumulative_hash = get_cumulative_hash(params_by_phase, phase_idx)

            cached = self.phase_db.get_cached_result(phase_key, cumulative_hash)
            
            if cached:
                cached_path = cached.get("result_path")
                if not isinstance(cached_path, str) or not os.path.isdir(cached_path):
                    logger.warning(
                        "Ignoring stale cache entry for phase %s (%s): %s",
                        phase_idx,
                        phase_name,
                        cached_path,
                    )
                    self._invalidate_cache_entry(phase_key, cumulative_hash)
                    cache_misses += 1
                    break
                logger.info(f"Cache hit for phase {phase_idx} ({phase_name})")
                cache_hits += 1
                cache_hit_phases.append(phase_idx)
                cached_result_path = cached_path
                if 'metrics' in cached:
                    final_metrics.update(cached['metrics'])
                start_phase = phase_idx + 1
            else:
                cache_misses += 1
                break
        
        # 2. Setup run directory
        variant_suffix = format_run_variant(experiment_dir, run_name)
        variant_parts = variant_suffix.split("/")
        current_result_dir = os.path.join(
            self.orfs.flow_dir,
            "results",
            self.orfs.platform,
            self.orfs.design,
            *variant_parts,
        )
        
        if cached_result_path and start_phase <= max(sorted_phases):
             logger.info(f"Resuming from phase {start_phase}. Copying artifacts from {cached_result_path}")
             self._copy_artifacts(cached_result_path, current_result_dir)
        
        # 3. Execute remaining phases
        success: bool = True
        faulty_phase: Optional[str] = None
        
        for phase_idx in range(start_phase, max(sorted_phases) + 1):
            phase_name = self.flow_phases[phase_idx]
            
            logger.info(f"Executing phase {phase_idx}: {phase_name}")
            
            # Merge all params up to this phase? Or just pass current phase params?
            # ORFS make targets typically need all previous params if they re-run flow, 
            # but if we are running just a target, we pass relevant params.
            # However, safer to pass all params accumulated so far.
            
            # Actually, we should pass all params for the entire flow to the make command,
            # because some variables might be used globally (e.g. CLOCK_PERIOD).
            
            # Accumulate params
            all_params: Dict[str, Any] = {}
            for i in range(1, phase_idx + 1):
                all_params.update(params_by_phase.get(i, {}))
            
            phase_start = time.perf_counter()
            success = self.orfs.run_target(
                target=phase_name,
                params=all_params,
                run_name=run_name,
                experiment_dir=experiment_dir
            )
            phase_runtime_s[phase_idx] = time.perf_counter() - phase_start
            
            if not success:
                logger.error(f"Phase {phase_idx} ({phase_name}) failed.")
                faulty_phase = phase_name
                failure_reason = getattr(self.orfs, "last_failure_reason", None)
                break
                
            # 4. Cache the new result
            cumulative_hash = get_cumulative_hash(params_by_phase, phase_idx)
            
            # We assume the results are in current_result_dir. 
            # We can cache this specific directory as the result for this phase.
            # But wait, if we continue to the next phase, the directory will be modified.
            # So we should probably snapshot the results? 
            # Or just point to this directory?
            
            # If we point to this directory, and subsequent phases modify files (e.g. overwrite 2_floorplan.def?),
            # then the cache for phase 2 is corrupted.
            # ORFS usually produces distinct files: 1_synth.v, 2_floorplan.def, etc.
            # So it *should* be safe to reuse the directory if files are distinct.
            # HOWEVER, if we have multiple runs, we can't point multiple cache entries to the SAME directory 
            # if they diverge later.
            
            # Since `current_result_dir` is unique to `run_name` (which is unique per full path),
            # it is safe to point to it. 
            # BUT, if we have a cache HIT later, we copy from here to a NEW run_name.
            # So checking "is it safe" -> Yes, because we treat the cached dir as read-only source for copy.
            
            # Wait, `run_name` is unique for every MCTS simulation.
            # So `current_result_dir` is unique.
            # So we can safely store this path in the DB.
            
            metrics = self.orfs.parse_metrics(run_name, experiment_dir, all_params)
            self.phase_db.save_result(f"{phase_idx}_{phase_name}", cumulative_hash, current_result_dir, metrics)
            final_metrics.update(metrics)

        resumed_from_phase = start_phase if cache_hits > 0 else None
        self.last_run_stats = {
            "cache_hits": cache_hits,
            "cache_misses": cache_misses,
            "cache_hit_phases": cache_hit_phases,
            "resumed_from_phase": resumed_from_phase,
            "phase_runtime_s": phase_runtime_s,
            "total_phase_runtime_s": float(sum(phase_runtime_s.values())),
            "failure_reason": failure_reason,
        }
        
        return success, final_metrics, faulty_phase
