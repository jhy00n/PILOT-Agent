from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Dict, List, Mapping, Optional

try:
    from openai import OpenAI
except Exception:  # pragma: no cover - dependency availability varies by environment
    OpenAI = None  # type: ignore[assignment]

from utils.events import ExperimentEventLogger, timed_event
from utils.tracing import sanitize_llm_output, sanitize_messages, weave_attributes, weave_llm_op

logger = logging.getLogger(__name__)


class BenchmarkLLMClient:
    def __init__(
        self,
        *,
        model: str = "deepseek-chat",
        temperature: float = 0.2,
        event_logger: ExperimentEventLogger | None = None,
        llm_config: Mapping[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.event_logger = event_logger
        cfg = dict(llm_config or {})
        self.retry_attempts = max(1, int(cfg.get("retry_attempts", cfg.get("retries", 3))))
        timeout_raw = cfg.get("request_timeout_s", cfg.get("timeout_s"))
        self.request_timeout_s = float(timeout_raw) if timeout_raw is not None else None
        self.last_call_failure_kind: Optional[str] = None
        self.last_call_failure_detail: Optional[str] = None

        resolved = self._resolve_provider_config(model=model, llm_config=cfg)
        self.provider = str(resolved["provider"])
        self.api_key_env = str(resolved["api_key_env"])
        self.base_url = resolved["base_url"]

        self.api_key = os.getenv(self.api_key_env)
        if not self.api_key and self.api_key_env != "OPENAI_API_KEY":
            self.api_key = os.getenv("OPENAI_API_KEY")

        self.enabled = bool(self.api_key and OpenAI is not None)
        if not self.enabled:
            self.client = None
            if OpenAI is None:
                logger.warning("OpenAI SDK unavailable. ORFS benchmark policy will use fallback sampling.")
            else:
                logger.warning(
                    "No API key found for provider=%s (%s). ORFS benchmark policy will use fallback sampling.",
                    self.provider,
                    self.api_key_env,
                )
            return

        self.client = OpenAI(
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

        defaults: Dict[str, Dict[str, Any]] = {
            "deepseek": {
                "api_key_env": "DEEPSEEK_API_KEY",
                "base_url": "https://api.deepseek.com",
            },
            "openai": {
                "api_key_env": "OPENAI_API_KEY",
                "base_url": None,
            },
        }
        provider_defaults = defaults.get(provider, defaults["openai"])
        api_key_env = str(cfg.get("api_key_env") or provider_defaults["api_key_env"])
        base_url = cfg.get("base_url", provider_defaults["base_url"])
        if isinstance(base_url, str):
            base_url = base_url.strip() or None
        return {
            "provider": provider,
            "api_key_env": api_key_env,
            "base_url": base_url,
        }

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
    def _classify_transport_error(exc: Exception) -> str:
        detail = str(exc).lower()
        if "timeout" in detail or "timed out" in detail:
            return "timeout"
        return "transport"

    @weave_llm_op(name="benchmark.call_json", kind="LLM")
    def call_json(
        self,
        *,
        messages: List[Dict[str, str]],
        iter_idx: int,
        retries: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        if not self.enabled or self.client is None:
            return None

        retry_limit = max(1, int(retries if retries is not None else self.retry_attempts))
        self.last_call_failure_kind = None
        self.last_call_failure_detail = None

        for attempt in range(retry_limit):
            content = ""
            try:
                request_kwargs: Dict[str, Any] = {
                    "model": self.model,
                    "messages": messages,
                    "temperature": self.temperature,
                    "response_format": {"type": "json_object"},
                }
                if self.request_timeout_s is not None and self.request_timeout_s > 0:
                    request_kwargs["timeout"] = self.request_timeout_s

                logger.debug(
                    "Benchmark LLM call: provider=%s model=%s attempt=%s/%s payload=%s",
                    self.provider,
                    self.model,
                    attempt + 1,
                    retry_limit,
                    sanitize_messages(messages),
                )
                with weave_attributes(
                    {
                        "llm_provider": self.provider,
                        "llm_model": self.model,
                        "llm_retry_limit": retry_limit,
                        "llm_message_count": len(messages),
                    }
                ):
                    with timed_event(self.event_logger, "llm", iter_idx=iter_idx):
                        response = self.client.chat.completions.create(**request_kwargs)
                content = self._extract_response_content(response)
                payload = json.loads(content)
                logger.debug(
                    "Benchmark LLM response: model=%s shape=%s output=%s",
                    self.model,
                    self._summarize_response_shape(response),
                    sanitize_llm_output(payload),
                )
                return payload
            except json.JSONDecodeError as exc:
                self.last_call_failure_kind = "json_decode"
                self.last_call_failure_detail = str(exc)
                logger.warning(
                    "Benchmark LLM returned invalid JSON (model=%s attempt=%s/%s): %s | preview=%r",
                    self.model,
                    attempt + 1,
                    retry_limit,
                    exc,
                    content[:200],
                )
            except ValueError as exc:
                self.last_call_failure_kind = "response_schema"
                self.last_call_failure_detail = str(exc)
                logger.warning(
                    "Benchmark LLM returned malformed response (model=%s attempt=%s/%s): %s",
                    self.model,
                    attempt + 1,
                    retry_limit,
                    exc,
                )
            except Exception as exc:  # pragma: no cover - network/SDK failures are environment-specific
                self.last_call_failure_kind = self._classify_transport_error(exc)
                self.last_call_failure_detail = str(exc)
                logger.warning(
                    "Benchmark LLM call failed (provider=%s model=%s attempt=%s/%s kind=%s): %s",
                    self.provider,
                    self.model,
                    attempt + 1,
                    retry_limit,
                    self.last_call_failure_kind,
                    exc,
                )
            if attempt + 1 < retry_limit:
                time.sleep(2 * (attempt + 1))
        return None

    def call_tool(
        self,
        *,
        messages: List[Dict[str, str]],
        tool: Dict[str, Any],
        iter_idx: int,
        retries: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        if not self.enabled or self.client is None:
            return None

        function_spec = (tool or {}).get("function") or {}
        function_name = function_spec.get("name")
        if not function_name:
            return None

        retry_limit = max(1, int(retries if retries is not None else self.retry_attempts))
        for attempt in range(retry_limit):
            try:
                request_kwargs: Dict[str, Any] = {
                    "model": self.model,
                    "messages": messages,
                    "temperature": self.temperature,
                    "tools": [tool],
                    "tool_choice": {"type": "function", "function": {"name": function_name}},
                }
                if self.request_timeout_s is not None and self.request_timeout_s > 0:
                    request_kwargs["timeout"] = self.request_timeout_s

                with timed_event(self.event_logger, "llm", iter_idx=iter_idx):
                    response = self.client.chat.completions.create(**request_kwargs)

                choices = self._response_field(response, "choices")
                if not isinstance(choices, list) or not choices:
                    raise ValueError("LLM tool response missing choices")
                message = self._response_field(choices[0], "message")
                tool_calls = getattr(message, "tool_calls", None) or []
                if not tool_calls:
                    raise ValueError("LLM tool response missing tool calls")
                arguments = getattr(tool_calls[0].function, "arguments", None) or "{}"
                return json.loads(arguments)
            except json.JSONDecodeError as exc:
                logger.warning(
                    "Benchmark LLM tool call returned invalid JSON (model=%s function=%s attempt=%s/%s): %s",
                    self.model,
                    function_name,
                    attempt + 1,
                    retry_limit,
                    exc,
                )
            except Exception as exc:  # pragma: no cover - network/SDK failures are environment-specific
                logger.warning(
                    "Benchmark LLM tool call failed (provider=%s model=%s function=%s attempt=%s/%s): %s",
                    self.provider,
                    self.model,
                    function_name,
                    attempt + 1,
                    retry_limit,
                    exc,
                )
            if attempt + 1 < retry_limit:
                time.sleep(2 * (attempt + 1))
        return None
