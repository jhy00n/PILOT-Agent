import os
import json
import logging
import time
from typing import Any, Dict, List, Mapping, Optional

from openai import OpenAI

from utils.events import ExperimentEventLogger, LlmUsageEvent, timed_event
from utils.tracing import (
    drop_self,
    sanitize_llm_output,
    sanitize_messages,
    weave_attributes,
    weave_set_call_summary,
    weave_llm_op,
)

logger = logging.getLogger(__name__)


class BaseAgent:
    def __init__(
        self,
        model: str = "deepseek-chat",
        temperature: float = 0.0,
        event_logger: ExperimentEventLogger | None = None,
        llm_config: Mapping[str, Any] | None = None,
    ) -> None:
        self.model: str = model
        self.temperature: float = temperature
        self.event_logger = event_logger
        self.retry_attempts: int = 3
        self.request_timeout_s: float | None = None
        self.last_call_failure_kind: Optional[str] = None
        self.last_call_failure_detail: Optional[str] = None
        resolved = self._resolve_provider_config(model=model, llm_config=llm_config)
        self.provider: str = str(resolved["provider"])
        self.api_key_env: str = str(resolved["api_key_env"])
        self.base_url: Optional[str] = resolved["base_url"]
        cfg = dict(llm_config or {})
        raw_max_tokens = cfg.get("max_tokens")
        self.max_tokens: Optional[int] = None
        if self.provider == "deepseek":
            if raw_max_tokens is None or str(raw_max_tokens).strip() == "":
                self.max_tokens = 8192
            else:
                self.max_tokens = max(1, int(raw_max_tokens))
        self.api_key: Optional[str] = os.getenv(self.api_key_env)
        if not self.api_key and self.api_key_env != "OPENAI_API_KEY":
            self.api_key = os.getenv("OPENAI_API_KEY")

        if not self.api_key:
            raise ValueError(
                f"API Key not found. Please set {self.api_key_env}"
                + (" or OPENAI_API_KEY." if self.api_key_env != "OPENAI_API_KEY" else ".")
            )

        self.client: OpenAI = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            max_retries=0,
        )

    @staticmethod
    def _resolve_provider_config(
        *,
        model: str,
        llm_config: Mapping[str, Any] | None,
    ) -> Dict[str, Any]:
        cfg = dict(llm_config or {})
        provider = str(cfg.get("provider") or "").strip().lower()
        if not provider:
            provider = "deepseek" if "deepseek" in str(model).lower() else "openai"

        provider_defaults: Dict[str, Dict[str, Any]] = {
            "deepseek": {
                "api_key_env": "DEEPSEEK_API_KEY",
                "base_url": "https://api.deepseek.com",
            },
            "openai": {
                "api_key_env": "OPENAI_API_KEY",
                "base_url": None,
            },
        }
        defaults = provider_defaults.get(provider, provider_defaults["openai"])
        api_key_env = str(cfg.get("api_key_env") or defaults["api_key_env"])
        base_url = cfg.get("base_url", defaults["base_url"])
        if isinstance(base_url, str):
            base_url = base_url.strip() or None
        return {
            "provider": provider,
            "api_key_env": api_key_env,
            "base_url": base_url,
        }

    @staticmethod
    def _sanitize_llm_inputs(*raw: Any) -> Any:
        cleaned = drop_self(*raw)
        if isinstance(cleaned, dict):
            safe = dict(cleaned)
            messages = safe.get("messages")
            if isinstance(messages, list):
                safe["messages"] = sanitize_messages(messages)
            return safe

        args_tuple, kwargs = cleaned
        args_tuple = tuple(args_tuple)
        if args_tuple:
            msgs = args_tuple[0]
            safe_msgs = sanitize_messages(msgs) if isinstance(msgs, list) else msgs
            args_tuple = (safe_msgs,) + args_tuple[1:]
        elif "messages" in kwargs:
            kwargs = dict(kwargs)
            kwargs["messages"] = sanitize_messages(kwargs["messages"])
        return args_tuple, kwargs

    @staticmethod
    def _response_field(payload: Any, key: str) -> Any:
        if isinstance(payload, dict):
            return payload.get(key)
        return getattr(payload, key, None)

    @classmethod
    def _coerce_response_text(cls, content: Any) -> Optional[str]:
        if isinstance(content, str):
            text = content.strip()
            return text or None
        if not isinstance(content, list):
            return None

        pieces: List[str] = []
        for part in content:
            if isinstance(part, str):
                pieces.append(part)
                continue
            text = cls._response_field(part, "text")
            if isinstance(text, str):
                pieces.append(text)
                continue
            if isinstance(text, dict):
                value = text.get("value")
                if isinstance(value, str):
                    pieces.append(value)
        joined = "".join(pieces).strip()
        return joined or None

    @classmethod
    def _summarize_response_shape(cls, response: Any) -> str:
        choices = cls._response_field(response, "choices")
        first_choice = choices[0] if isinstance(choices, list) and choices else None
        message = cls._response_field(first_choice, "message")
        content = cls._response_field(message, "content")
        finish_reason = cls._response_field(first_choice, "finish_reason")
        return (
            f"type={type(response).__name__}, "
            f"choices_type={type(choices).__name__ if choices is not None else 'None'}, "
            f"choices_len={len(choices) if isinstance(choices, list) else 'n/a'}, "
            f"has_message={message is not None}, "
            f"content_type={type(content).__name__ if content is not None else 'None'}, "
            f"finish_reason={finish_reason!r}"
        )

    @classmethod
    def _extract_response_content(cls, response: Any) -> str:
        output_text = cls._response_field(response, "output_text")
        if isinstance(output_text, str) and output_text.strip():
            return output_text.strip()

        choices = cls._response_field(response, "choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError(f"LLM response missing choices ({cls._summarize_response_shape(response)})")

        message = cls._response_field(choices[0], "message")
        if message is None:
            raise ValueError(f"LLM response missing message ({cls._summarize_response_shape(response)})")

        content = cls._response_field(message, "content")
        text = cls._coerce_response_text(content)
        if text is None:
            raise ValueError(f"LLM response missing textual content ({cls._summarize_response_shape(response)})")
        return text

    @staticmethod
    def _salvage_truncated_json(content: Optional[str]) -> Optional[Dict[str, Any]]:
        """Recover complete candidate objects from a truncated/malformed
        ``{"candidates": [ {...}, {...}, <cut>`` payload via stdlib raw_decode.
        Returns ``{"candidates": [...]}`` with the objects that parsed cleanly,
        or ``None`` if none could be recovered."""
        if not isinstance(content, str):
            return None
        start = content.find("[")
        if start == -1:
            return None
        decoder = json.JSONDecoder()
        items: List[Any] = []
        i, n = start + 1, len(content)
        while i < n:
            while i < n and content[i] in " \t\r\n,":
                i += 1
            if i >= n or content[i] == "]":
                break
            try:
                obj, i = decoder.raw_decode(content, i)
            except json.JSONDecodeError:
                break
            items.append(obj)
        return {"candidates": items} if items else None

    @weave_llm_op(
        name="agent.call_llm",
        kind="LLM",
        postprocess_inputs=_sanitize_llm_inputs,
        postprocess_output=sanitize_llm_output,
    )
    @staticmethod
    def _coerce_token_count(value: Any) -> Optional[int]:
        if isinstance(value, bool):
            return None
        if isinstance(value, int):
            return value
        if isinstance(value, float):
            return int(value)
        return None

    def _log_llm_usage(self, response: Any) -> None:
        """Emit token usage from an OpenAI-style response to events.jsonl.

        Best-effort: never raises into the call path. ``response.usage`` may be
        absent for some providers, in which case nothing is logged.
        """
        if self.event_logger is None:
            return
        try:
            usage = getattr(response, "usage", None)
            if usage is None:
                return
            prompt_tokens = self._coerce_token_count(getattr(usage, "prompt_tokens", None))
            completion_tokens = self._coerce_token_count(getattr(usage, "completion_tokens", None))
            total_tokens = self._coerce_token_count(getattr(usage, "total_tokens", None))
            if total_tokens is None and (prompt_tokens is not None or completion_tokens is not None):
                total_tokens = (prompt_tokens or 0) + (completion_tokens or 0)
            if prompt_tokens is None and completion_tokens is None and total_tokens is None:
                return
            self.event_logger.log(
                LlmUsageEvent(
                    event_type="llm_usage",
                    exp_id=self.event_logger.exp_id,
                    method_id=self.event_logger.method_id,
                    benchmark_id=self.event_logger.benchmark_id,
                    seed=self.event_logger.seed,
                    timestamp=time.time(),
                    iter_idx=0,
                    model=str(self.model),
                    role=type(self).__name__,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                )
            )
        except Exception as exc:  # pragma: no cover - logging must never break calls
            logger.debug("Failed to log LLM token usage: %s", exc)

    def call_llm(
        self,
        messages: List[Dict[str, str]],
        response_format: str = "json_object",
        retries: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Calls the LLM with retry logic.
        """
        retry_limit = max(1, int(retries if retries is not None else self.retry_attempts))
        self.last_call_failure_kind = None
        self.last_call_failure_detail = None
        attempt_errors: List[Dict[str, Any]] = []
        for attempt in range(retry_limit):
            try:
                request_kwargs: Dict[str, Any] = {
                    "model": self.model,
                    "messages": messages,
                    "temperature": self.temperature,
                }
                if response_format:
                    request_kwargs["response_format"] = {"type": response_format}
                if self.request_timeout_s is not None and self.request_timeout_s > 0:
                    request_kwargs["timeout"] = self.request_timeout_s
                max_tokens = getattr(self, "max_tokens", None)
                provider = str(getattr(self, "provider", "") or "").strip().lower()
                if provider == "deepseek" and isinstance(max_tokens, int) and max_tokens > 0:
                    request_kwargs["max_tokens"] = max_tokens
                with weave_attributes(
                    {
                        "llm_model": self.model,
                        "llm_response_format": response_format,
                        "llm_retry_limit": retry_limit,
                        "llm_message_count": len(messages),
                    }
                ):
                    with timed_event(self.event_logger, "llm", iter_idx=0):
                        response: Any = self.client.chat.completions.create(**request_kwargs)
                # Record token usage as soon as the response is obtained: the
                # tokens are billed regardless of whether our downstream JSON
                # parse succeeds, so log before content extraction can raise.
                self._log_llm_usage(response)
                response_shape = self._summarize_response_shape(response)
                content = self._extract_response_content(response)
                payload = json.loads(content)
                weave_set_call_summary(
                    {
                        "status": "ok",
                        "attempt_used": attempt + 1,
                        "retry_limit": retry_limit,
                        "response_shape": response_shape,
                        "output_preview": sanitize_llm_output(payload),
                    }
                )
                return payload
            except json.JSONDecodeError as exc:
                # DeepSeek's JSON mode occasionally truncates/malforms mid-array;
                # a naive json.loads would discard the whole response (incl. the
                # complete candidates before the cut) and fall back to jittered
                # params. Salvage the complete objects so the run stays LLM-driven.
                salvaged = self._salvage_truncated_json(content)
                if salvaged is not None:
                    logger.warning(
                        "LLM JSON truncated (attempt %s/%s); salvaged %s complete candidate(s).",
                        attempt + 1, retry_limit, len(salvaged.get("candidates", [])),
                    )
                    weave_set_call_summary({
                        "status": "salvaged", "attempt_used": attempt + 1,
                        "retry_limit": retry_limit,
                        "output_preview": sanitize_llm_output(salvaged),
                    })
                    return salvaged
                self.last_call_failure_kind = "json_decode"
                self.last_call_failure_detail = str(exc)
                attempt_errors.append(
                    {
                        "attempt": attempt + 1,
                        "kind": self.last_call_failure_kind,
                        "detail": str(exc),
                        "content_preview": content[:200],
                    }
                )
                logger.warning(
                    "LLM call returned invalid JSON (attempt %s/%s): %s | preview=%r",
                    attempt + 1,
                    retry_limit,
                    exc,
                    content[:200],
                )
            except TimeoutError as exc:
                self.last_call_failure_kind = "timeout"
                self.last_call_failure_detail = str(exc)
                attempt_errors.append(
                    {
                        "attempt": attempt + 1,
                        "kind": self.last_call_failure_kind,
                        "detail": str(exc),
                    }
                )
                logger.warning("LLM call timed out (attempt %s/%s): %s", attempt + 1, retry_limit, exc)
            except ValueError as exc:
                self.last_call_failure_kind = "response_schema"
                self.last_call_failure_detail = str(exc)
                attempt_errors.append(
                    {
                        "attempt": attempt + 1,
                        "kind": self.last_call_failure_kind,
                        "detail": str(exc),
                    }
                )
                logger.warning("LLM call returned malformed response (attempt %s/%s): %s", attempt + 1, retry_limit, exc)
            except Exception as e:
                detail = str(e)
                kind = "transport"
                lowered = detail.lower()
                if "timeout" in lowered or "timed out" in lowered:
                    kind = "timeout"
                self.last_call_failure_kind = kind
                self.last_call_failure_detail = detail
                attempt_errors.append(
                    {
                        "attempt": attempt + 1,
                        "kind": kind,
                        "detail": detail,
                    }
                )
                logger.warning(f"LLM call failed (attempt {attempt+1}/{retry_limit}): {e}")
            if attempt + 1 < retry_limit:
                time.sleep(2 * (attempt + 1))

        weave_set_call_summary(
            {
                "status": "failed",
                "attempt_used": retry_limit,
                "retry_limit": retry_limit,
                "failure_kind": self.last_call_failure_kind,
                "failure_detail": self.last_call_failure_detail,
                "attempt_errors": attempt_errors[-3:],
            }
        )
        logger.error(
            "LLM call exhausted retries; returning None. kind=%s detail=%s",
            self.last_call_failure_kind,
            self.last_call_failure_detail,
        )
        return None
