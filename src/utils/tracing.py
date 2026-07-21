from __future__ import annotations

import hashlib
import importlib
import io
import json
import logging
import os
from functools import wraps
from contextlib import ContextDecorator, nullcontext, redirect_stderr, redirect_stdout
from typing import Any, Dict, Mapping, MutableMapping, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)


def _import_weave_package() -> Any:
    return importlib.import_module("weave")


_WEAVE_MODULE: Any = None
_WEAVE_PROJECT: Optional[str] = None


class _NoOpWeave:
    def op(self, *_: Any, **__: Any):
        def decorator(fn: Any) -> Any:
            return fn
        return decorator

    def thread(self, *_: Any, **__: Any) -> ContextDecorator:
        return nullcontext()


class _WeaveAdapter(_NoOpWeave):
    def __init__(self, module_getter: Any) -> None:
        self._module_getter = module_getter

    def _module(self) -> Any:
        return self._module_getter()

    def op(self, *args: Any, **kwargs: Any):
        name = kwargs.pop("name", None)
        kind = kwargs.pop("kind", None)
        postprocess_inputs = kwargs.pop("postprocess_inputs", None)
        postprocess_output = kwargs.pop("postprocess_output", None)
        if args and callable(args[0]) and len(args) == 1 and not kwargs and name is None and kind is None and postprocess_inputs is None and postprocess_output is None:
            return self._decorate(args[0], name=None, kind=None, postprocess_inputs=None, postprocess_output=None)

        def decorator(fn: Any) -> Any:
            return self._decorate(
                fn,
                name=name,
                kind=kind,
                postprocess_inputs=postprocess_inputs,
                postprocess_output=postprocess_output,
            )

        return decorator

    def _decorate(
        self,
        fn: Any,
        *,
        name: Optional[str],
        kind: Optional[str],
        postprocess_inputs: Any,
        postprocess_output: Any,
    ) -> Any:
        module = self._module()
        if module is None:
            return fn

        @wraps(fn)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            attrs: Dict[str, Any] = {}
            if kind is not None:
                attrs["call_kind"] = kind
            if callable(postprocess_inputs):
                try:
                    attrs["inputs_preview"] = postprocess_inputs(args, kwargs)
                except Exception as exc:
                    attrs["inputs_preview_error"] = str(exc)
            with _mute_weave_console_output():
                with weave_attributes(attrs):
                    result = fn(*args, **kwargs)
            if callable(postprocess_output):
                try:
                    call = getattr(module, "get_current_call", lambda: None)()
                    if call is not None:
                        summary = getattr(call, "summary", None)
                        if isinstance(summary, MutableMapping):
                            summary["output_preview"] = postprocess_output(result)
                except Exception:
                    pass
            return result

        op_factory = getattr(module, "op", None)
        if not callable(op_factory):
            return wrapped
        woven = None
        if name is not None:
            try:
                woven = op_factory(name=name)(wrapped)
            except TypeError:
                logger.debug("weave.op(name=...) unsupported; falling back to unnamed op.")
        if woven is None:
            woven = op_factory(wrapped)

        @wraps(fn)
        def quiet_woven(*args: Any, **kwargs: Any) -> Any:
            with _mute_weave_console_output():
                return woven(*args, **kwargs)

        return quiet_woven

    def thread(self, *args: Any, **kwargs: Any) -> ContextDecorator:
        module = self._module()
        if module is None:
            return nullcontext()
        thread_fn = getattr(module, "thread", None)
        if callable(thread_fn):
            try:
                return thread_fn(*args, **kwargs)
            except Exception:
                return nullcontext()
        return nullcontext()


weave = _WeaveAdapter(lambda: _WEAVE_MODULE)


def weave_llm_op(*_: Any, **__: Any):
    return weave.op(*_, **__)


def init_weave(
    *,
    enabled: bool = True,
    project: Optional[str] = None,
    entity: Optional[str] = None,
) -> None:
    global _WEAVE_MODULE, _WEAVE_PROJECT
    if not enabled:
        return
    if _WEAVE_MODULE is not None:
        return
    try:
        module = _import_weave_package()
    except Exception as exc:
        logger.warning("Weave not available; tracing disabled: %s", exc)
        return

    project_name = project or os.getenv("WEAVE_PROJECT")
    entity_name = entity or os.getenv("WEAVE_ENTITY")
    project_ref = project_name
    if project_name and entity_name and "/" not in project_name:
        project_ref = f"{entity_name}/{project_name}"

    init_fn = getattr(module, "init", None)
    if callable(init_fn):
        try:
            with _mute_weave_console_output():
                if project_ref:
                    init_fn(project_ref)
                else:
                    init_fn()
        except TypeError:
            try:
                with _mute_weave_console_output():
                    init_fn(project_name)
            except Exception as exc:
                logger.warning("Failed to initialize Weave tracing: %s", exc)
                return
        except Exception as exc:
            logger.warning("Failed to initialize Weave tracing: %s", exc)
            return

    _WEAVE_MODULE = module
    _WEAVE_PROJECT = project_ref or project_name
    logger.info("Weave tracing enabled%s.", f" for {_WEAVE_PROJECT}" if _WEAVE_PROJECT else "")


def finish_weave() -> None:
    global _WEAVE_MODULE, _WEAVE_PROJECT
    if _WEAVE_MODULE is None:
        return
    finish_fn = getattr(_WEAVE_MODULE, "finish", None)
    if callable(finish_fn):
        try:
            with _mute_weave_console_output():
                finish_fn()
        except Exception as exc:
            logger.warning("Failed to finish Weave tracing cleanly: %s", exc)
    _WEAVE_MODULE = None
    _WEAVE_PROJECT = None



def weave_attributes(attrs: Mapping[str, Any]) -> ContextDecorator:
    if not attrs or _WEAVE_MODULE is None:
        return nullcontext()
    attrs_fn = getattr(_WEAVE_MODULE, "attributes", None)
    if not callable(attrs_fn):
        return nullcontext()
    try:
        return attrs_fn(dict(attrs))
    except Exception:
        return nullcontext()


def weave_get_current_call() -> Any:
    if _WEAVE_MODULE is None:
        return None
    getter = getattr(_WEAVE_MODULE, "get_current_call", None)
    if not callable(getter):
        return None
    try:
        return getter()
    except Exception:
        return None


def weave_set_call_summary(payload: Mapping[str, Any]) -> None:
    if not payload:
        return
    call = weave_get_current_call()
    if call is None:
        return
    summary = getattr(call, "summary", None)
    if not isinstance(summary, MutableMapping):
        return
    try:
        for key, value in payload.items():
            summary[key] = value
    except Exception:
        return


def _weave_console_quiet_enabled() -> bool:
    value = str(os.getenv("WEAVE_QUIET", "1")).strip().lower()
    return value not in {"0", "false", "no", "off"}


def _mute_weave_console_output() -> ContextDecorator:
    if not _weave_console_quiet_enabled():
        return nullcontext()
    sink = io.StringIO()
    return _CombinedRedirect(redirect_stdout(sink), redirect_stderr(sink))


class _CombinedRedirect(ContextDecorator):
    def __init__(self, *contexts: ContextDecorator) -> None:
        self._contexts = contexts

    def __enter__(self) -> Any:
        for ctx in self._contexts:
            ctx.__enter__()
        return None

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        suppressed = False
        for ctx in reversed(self._contexts):
            suppressed = bool(ctx.__exit__(exc_type, exc, tb)) or suppressed
        return suppressed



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


