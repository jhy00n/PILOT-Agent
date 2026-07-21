
import os
import json
import subprocess
import logging
from typing import Any, Dict, List, Optional

from utils.paths import format_run_variant
from utils.tracing import drop_self, redact_string, summarize_orfs_result, weave

logger = logging.getLogger(__name__)

def _compact_params(params: Dict[str, Any]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    for idx, (key, value) in enumerate(sorted(params.items())):
        if idx >= 8:
            summary["..."] = f"+{len(params) - 8} more"
            break
        summary[key] = value
    return summary


def _run_target_inputs(*raw: Any):
    cleaned = drop_self(*raw)
    if isinstance(cleaned, dict):
        safe = dict(cleaned)
        params = safe.get("params")
        if isinstance(params, dict):
            safe["params"] = _compact_params(params)
        return safe

    args, kwargs = cleaned
    args = list(args)
    if len(args) > 1 and isinstance(args[1], dict):
        args[1] = _compact_params(args[1])
    elif "params" in kwargs:
        kwargs = dict(kwargs)
        kwargs["params"] = _compact_params(kwargs["params"])
    return tuple(args), kwargs


def _run_target_output(result: bool) -> Dict[str, Any]:
    return {"success": bool(result)}


def _parse_metrics_output(metrics: Dict[str, Optional[float]]) -> Dict[str, Optional[float]]:
    keys = (
        "power",
        "timing",
        "area",
        "effective_clock_period",
        "synth_power",
        "synth_area",
        "place_power",
        "place_area",
        "place_effective_clock_period",
        "cts_power",
        "cts_area",
        "cts_effective_clock_period",
        "grt_power",
        "grt_area",
        "grt_effective_clock_period",
        "wirelength",
        "cts_wirelength_estimated",
        "grt_wirelength_estimated",
    )
    return {k: metrics.get(k) for k in keys if k in metrics}


class ORFSInterface:
    def __init__(self, flow_dir: str, platform: str, design: str, base_sdc_path: str) -> None:
        self.flow_dir: str = flow_dir
        self.platform: str = platform
        self.design: str = design
        self.base_sdc_path: str = base_sdc_path
        self.last_failure_reason: Optional[str] = None

    def _create_temporary_sdc(self, run_dir: str, clk_period: float) -> str:
        """
        Creates a temporary SDC file with the specified clock period.
        """
        if not os.path.exists(self.base_sdc_path):
             logger.warning(f"Base SDC file not found: {self.base_sdc_path}")
             return self.base_sdc_path # Fallback

        temp_sdc_path: str = os.path.join(run_dir, "generated.sdc")
        os.makedirs(run_dir, exist_ok=True)

        try:
            with open(self.base_sdc_path, 'r') as f_in:
                lines = f_in.readlines()
            
            # Construct new content in memory
            new_content: List[str] = []
            modified: bool = False
            for line in lines:
                if line.strip().startswith("set clk_period"):
                     new_content.append(f"set clk_period {clk_period}\n")
                     modified = True
                else:
                    new_content.append(line)
            
            if not modified:
                logger.warning(f"Could not find 'set clk_period' in {self.base_sdc_path}")
            
            new_content_str: str = "".join(new_content)
            
            # Check existing file content
            if os.path.exists(temp_sdc_path):
                with open(temp_sdc_path, 'r') as f_existing:
                    existing_content = f_existing.read()
                if existing_content == new_content_str:
                    logger.debug(f"SDC content unchanged. Skipping write to preserve timestamp: {temp_sdc_path}")
                    return temp_sdc_path

            # Write new content
            with open(temp_sdc_path, 'w') as f_out:
                f_out.write(new_content_str)
            
            return temp_sdc_path
        except IOError as e:
            logger.error(f"Failed to create temp SDC: {e}")
            return self.base_sdc_path

    @weave.op(
        name="orfs.run_openroad",
        postprocess_inputs=_run_target_inputs,
        postprocess_output=_run_target_output,
    )
    def run_target(
        self,
        target: str,
        params: Dict[str, Any],
        run_name: str,
        experiment_dir: str,
        cpu_per_run: int = 4,
        timeout_minutes: int = 60,
    ) -> bool:
        """
        Executes a 'make' target (e.g., 'synthesis', 'floorplan', 'route').
        """
        # Ensure params uses uppercase keys
        params = {k.upper(): v for k, v in params.items()}
        
        # Custom Output directory structure:
        # User confirmed standard ORFS structure:
        # flow/
        #   |-- results/{platform}/{design}/{variant}/
        #   |-- objects/{platform}/{design}/{variant}/
        #   |-- reports/{platform}/{design}/{variant}/
        #   |-- logs/{platform}/{design}/{variant}/
        
        variant = format_run_variant(experiment_dir, run_name)
        variant_parts = variant.split("/")
        base_log_dir: str = os.path.join(self.flow_dir, "logs", self.platform, self.design, *variant_parts)
        os.makedirs(base_log_dir, exist_ok=True)
        
        # Handle SDC
        # We can put temp SDC in logs or Objects. 
        # Since Objects dir is created by Make, we might not want to pre-create it unless necessary.
        # But we need to write SDC before Make.
        # Let's use log dir for SDC or a temp dir.
        
        sdc_file: str = self.base_sdc_path
        if "CLOCK_PERIOD" in params:
             sdc_file = self._create_temporary_sdc(base_log_dir, params["CLOCK_PERIOD"])

        # Construct Make Command
        cmd: List[str] = [
            "make",
            target,
            f"DESIGN_CONFIG=designs/{self.platform}/{self.design}/config.mk",
            f"SDC_FILE={os.path.abspath(sdc_file)}",
            f"PLATFORM={self.platform}",
            f"FLOW_VARIANT={variant}",
            f"NUM_CORES={cpu_per_run}",
            "EQUIVALENCE_CHECK=0"
        ]

        # Add other params
        for k, v in params.items():
            if k != "CLOCK_PERIOD":
                cmd.append(f"{k}='{v}'")

        stdout_log: str = os.path.join(base_log_dir, f"make_{target}.log")
        stderr_log: str = os.path.join(base_log_dir, f"make_{target}.err")

        logger.info(f"Running target '{target}' for {run_name} (Variant: {variant})")
        logger.debug(f"Command: {' '.join(cmd)}")
        self.last_failure_reason = None
        
        try:
            with open(stdout_log, 'w') as f_out, open(stderr_log, 'w') as f_err:
                subprocess.run(
                    cmd,
                    cwd=self.flow_dir,
                    check=True,
                    stdout=f_out,
                    stderr=f_err,
                    timeout=timeout_minutes * 60
                )
            return True
        except subprocess.CalledProcessError:
            logger.error(f"Make target '{target}' failed for {run_name}. Check {stdout_log}")
            self.last_failure_reason = "failed"
            return False
        except subprocess.TimeoutExpired:
            logger.error(f"Make target '{target}' timed out for {run_name}")
            self.last_failure_reason = "timeout"
            return False


    def get_metric(self, json_path: str, key: str) -> Optional[float]:
        """
        Helper to read a metric from a JSON file.
        """
        if not os.path.exists(json_path):
            return None
        try:
            with open(json_path, 'r') as f:
                data = json.load(f)
            return data.get(key)
        except Exception as e:
            logger.warning(f"Failed to read metric {key} from {json_path}: {e}")
            return None

    def _get_clock_period(self, params: Optional[Dict[int, Dict[str, Any]]]) -> float:
        """
        Extracts clock period from parameters or defaults.
        """
        if params and "CLOCK_PERIOD" in params:
             return float(params["CLOCK_PERIOD"])
        if params and 1 in params and 'CLOCK_PERIOD' in params[1]:
             return float(params[1]['CLOCK_PERIOD'])
        
        # Try to parse from base SDC
        try:
            if os.path.exists(self.base_sdc_path):
                import re
                with open(self.base_sdc_path, 'r') as f:
                    content: str = f.read()
                    # Look for "set clk_period X" or "create_clock -period X"
                    # Pattern 1: set clk_period 1.2
                    match = re.search(r'set\s+clk_period\s+([\d\.]+)', content)
                    if match:
                        return float(match.group(1))
                    
                    # Pattern 2: create_clock ... -period 1.2
                    match = re.search(r'create_clock\s+.*-period\s+([\d\.]+)', content)
                    if match:
                        return float(match.group(1))
        except Exception as e:
            logger.warning(f"Failed to parse clock period from SDC: {e}")
            
        return 0.0

    def _clock_period_from_fmax(self, fmax_hz: Optional[float]) -> Optional[float]:
        if fmax_hz is None:
            return None
        try:
            fmax = float(fmax_hz)
        except (TypeError, ValueError):
            return None
        if fmax <= 0:
            return None
        return 1.0e12 / fmax

    @weave.op(
        name="orfs.parse_metrics",
        postprocess_inputs=drop_self,
        postprocess_output=_parse_metrics_output,
    )
    def parse_metrics(
        self,
        run_name: str,
        experiment_dir: str,
        params: Optional[Dict[int, Dict[str, Any]]] = None,
    ) -> Dict[str, Optional[float]]:
        """
        Parses available metrics from the run directory.
        """
        # With FLOW_VARIANT = {experiment_dir}/run_{run_name}
        variant = format_run_variant(experiment_dir, run_name)
        variant_parts = variant.split("/")
        
        # Standard ORFS paths
        dir_reports = os.path.join(self.flow_dir, "reports", self.platform, self.design, *variant_parts)
        dir_logs = os.path.join(self.flow_dir, "logs", self.platform, self.design, *variant_parts)
        dir_objects = os.path.join(self.flow_dir, "objects", self.platform, self.design, *variant_parts)
        dir_results = os.path.join(self.flow_dir, "results", self.platform, self.design, *variant_parts)

        def find_file(filename: str) -> Optional[str]:
            for d in [dir_reports, dir_logs, dir_objects, dir_results]:
                p: str = os.path.join(d, filename)
                if os.path.exists(p):
                    return p
            return None
            
        # Try to find common metrics files (may not exist depending on phase)
        synth_json = find_file("1_1_yosys.json") 
        if not synth_json: synth_json = find_file("1_synth.json") # Fallback for some flow versions
        
        floorplan_json = find_file("2_1_floorplan.json")
        place_json = find_file("3_5_place_dp.json")
        cts_json = find_file("4_1_cts.json")
        grt_json = find_file("5_1_grt.json")
        route_json = find_file("5_2_route.json")
        final_json = find_file("6_report.json")
        
        metrics: Dict[str, Optional[float]] = {}
        
        # Synthesis metrics (Partial)
        if synth_json and os.path.exists(synth_json):
            # Synthesis often reports area/power estimates
            metrics['synth_area'] = self.get_metric(synth_json, "synthesis__design__instance__area")
            metrics['synth_power'] = self.get_metric(synth_json, "synthesis__power__total")
        
        # Floorplan metrics
        if floorplan_json and os.path.exists(floorplan_json):
            metrics['core_util'] = self.get_metric(floorplan_json, "floorplan__design__instance__utilization")

        # Detailed placement metrics
        if place_json and os.path.exists(place_json):
            metrics['place_area'] = self.get_metric(place_json, "detailedplace__design__instance__area")
            metrics['place_power'] = self.get_metric(place_json, "detailedplace__power__total")
            metrics['place_wirelength_estimated'] = self.get_metric(
                place_json, "detailedplace__route__wirelength__estimated"
            )
            metrics['place_setup_tns'] = self.get_metric(place_json, "detailedplace__timing__setup__tns")
            place_fmax = self.get_metric(place_json, "detailedplace__timing__fmax__clock:clk")
            if place_fmax is None:
                place_fmax = self.get_metric(place_json, "detailedplace__timing__fmax")
            metrics['place_effective_clock_period'] = self._clock_period_from_fmax(place_fmax)

        # CTS metrics provide the closest upstream-style surrogate for timing/power/area.
        if cts_json and os.path.exists(cts_json):
            metrics['cts_area'] = self.get_metric(cts_json, "cts__design__instance__area")
            metrics['cts_power'] = self.get_metric(cts_json, "cts__power__total")
            metrics['cts_wirelength_estimated'] = self.get_metric(cts_json, "cts__route__wirelength__estimated")
            metrics['cts_setup_tns'] = self.get_metric(cts_json, "cts__timing__setup__tns")
            metrics['cts_setup_worst_slack'] = self.get_metric(cts_json, "cts__timing__setup__ws")
            metrics['cts_hold_worst_slack'] = self.get_metric(cts_json, "cts__timing__hold__ws")
            clk_period = self._get_clock_period(params)
            if metrics.get('cts_setup_worst_slack') is not None and clk_period > 0:
                metrics['cts_effective_clock_period'] = clk_period - float(metrics['cts_setup_worst_slack'])
            else:
                cts_fmax = self.get_metric(cts_json, "cts__timing__fmax__clock:clk")
                if cts_fmax is None:
                    cts_fmax = self.get_metric(cts_json, "cts__timing__fmax")
                metrics['cts_effective_clock_period'] = self._clock_period_from_fmax(cts_fmax)

        # Global-route metrics provide a later surrogate before detailed routing/final signoff.
        if grt_json and os.path.exists(grt_json):
            metrics['grt_area'] = self.get_metric(grt_json, "globalroute__design__instance__area")
            metrics['grt_power'] = self.get_metric(grt_json, "globalroute__power__total")
            metrics['grt_wirelength_estimated'] = self.get_metric(
                grt_json, "globalroute__route__wirelength__estimated"
            )
            metrics['grt_global_wirelength'] = self.get_metric(grt_json, "globalroute__global_route__wirelength")
            metrics['grt_setup_tns'] = self.get_metric(grt_json, "globalroute__timing__setup__tns")
            grt_fmax = self.get_metric(grt_json, "globalroute__timing__fmax__clock:clk")
            if grt_fmax is None:
                grt_fmax = self.get_metric(grt_json, "globalroute__timing__fmax")
            metrics['grt_effective_clock_period'] = self._clock_period_from_fmax(grt_fmax)

        # Route metrics
        if route_json and os.path.exists(route_json):
            metrics['wirelength'] = self.get_metric(route_json, "detailedroute__route__wirelength")
            metrics['drc'] = self.get_metric(route_json, "detailedroute__route__drc_errors")
            metrics['drv'] = metrics.get('drc')

        # Final metrics
        if final_json and os.path.exists(final_json):
             metrics['setup_worst_slack'] = self.get_metric(final_json, "finish__timing__setup__ws")
             metrics['power'] = self.get_metric(final_json, "finish__power__total")
             metrics['area'] = self.get_metric(final_json, "finish__design__instance__area")
             
             # Calculate Effective Clock Period
             clk_period = self._get_clock_period(params)
             if metrics.get('setup_worst_slack') is not None and clk_period > 0:
                 metrics['effective_clock_period'] = clk_period - metrics['setup_worst_slack']
             else:
                 final_fmax = self.get_metric(final_json, "finish__timing__fmax__clock:clk")
                 if final_fmax is None:
                     final_fmax = self.get_metric(final_json, "finish__timing__fmax")
                 metrics['effective_clock_period'] = self._clock_period_from_fmax(final_fmax) or clk_period
             metrics['timing'] = metrics.get('effective_clock_period')

        return metrics
