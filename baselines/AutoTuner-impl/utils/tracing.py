from __future__ import annotations

import hashlib
import json
import os
from contextlib import ContextDecorator, nullcontext
from typing import Any, Dict, Mapping, MutableMapping, Optional, Sequence, Tuple


class _NoOpWeave:
    def op(self, *_: Any, **__: Any):
        def decorator(fn: Any) -> Any:
            return fn
        return decorator

    def thread(self, *_: Any, **__: Any) -> ContextDecorator:
        return nullcontext()


weave = _NoOpWeave()


def weave_llm_op(*_: Any, **__: Any):
    def decorator(fn: Any) -> Any:
        return fn
    return decorator


def init_weave(*_: Any, **__: Any) -> None:
    return None


def finish_weave() -> None:
    return None


def weave_enabled() -> bool:
    return False


def weave_attributes(attrs: Mapping[str, Any]) -> ContextDecorator:
    return nullcontext()


def iteration_attributes(**attrs: Any) -> Dict[str, Any]:
    return {key: value for key, value in attrs.items() if value is not None}


def drop_self(*raw: Any) -> Any:
    if len(raw) == 1 and isinstance(raw[0], Mapping):
        cleaned = dict(raw[0])
        cleaned.pop("self", None)
        return cleaned
    if len(raw) == 2:
        args, kwargs = raw
        args_tuple: Tuple[Any, ...] = tuple(args)
        kwargs_map: MutableMapping[str, Any] = dict(kwargs)
        if args_tuple and hasattr(args_tuple[0], "__class__"):
            return args_tuple[1:], kwargs_map
        kwargs_map.pop("self", None)
        return args_tuple, kwargs_map
    raise TypeError("drop_self expects either a mapping or (args, kwargs).")


def hash_payload(payload: Any) -> str:
    try:
        body = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    except Exception:
        body = str(payload).encode("utf-8")
    return hashlib.sha256(body).hexdigest()


def truncate(text: str, limit: int = 256) -> str:
    if text is None:
        return ""
    if len(text) <= limit:
        return text
    return text[:limit] + f"... (+{len(text) - limit} chars)"


def summarize_params(params: Mapping[str, Any], limit: int = 8) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    for index, (key, value) in enumerate(sorted(params.items())):
        if index >= limit:
            summary["..."] = f"+{len(params) - limit} more"
            break
        summary[key] = value
    return summary


def summarize_tree_node(node: Any) -> Dict[str, Any]:
    if node is None:
        return {}
    return {
        "phase_idx": getattr(node, "phase_idx", None),
        "visits": getattr(node, "visits", None),
        "params": summarize_params(getattr(node, "params", {}) or {}),
    }


def summarize_candidates(candidates: Sequence[Mapping[str, Any]], limit: int = 3) -> Sequence[Dict[str, Any]]:
    return [summarize_params(candidate) for candidate in list(candidates)[:limit]]


def sanitize_messages(messages: Sequence[Mapping[str, Any]], limit: int = 4) -> Sequence[Dict[str, Any]]:
    output = []
    for message in list(messages)[:limit]:
        output.append(
            {
                "role": message.get("role"),
                "preview": truncate(str(message.get("content", "")), 200),
                "hash": hash_payload(message.get("content", "")),
            }
        )
    return output


def sanitize_llm_output(output: Any) -> Dict[str, Any]:
    try:
        preview = truncate(json.dumps(output, sort_keys=True, default=str), 400)
    except Exception:
        preview = truncate(str(output), 400)
    return {"preview": preview, "hash": hash_payload(output)}


def summarize_orfs_result(
    success: bool,
    metrics: Optional[Mapping[str, Any]],
    faulty_phase: Optional[str],
    wall_time: Optional[float],
    cache_hit: Optional[bool] = None,
) -> Dict[str, Any]:
    return {
        "success": success,
        "faulty_phase": faulty_phase,
        "wall_time": wall_time,
        "cache_hit": cache_hit,
        "metrics": summarize_params(metrics or {}),
    }


def summarize_candidate_choice(candidate: Mapping[str, Any] | None) -> Dict[str, Any]:
    return summarize_params(candidate or {})


def redact_string(value: str) -> str:
    if not value:
        return value
    masked = value.replace(os.getcwd(), "<CWD>")
    return masked if len(masked) <= 160 else masked[:120] + "...<redacted>"
