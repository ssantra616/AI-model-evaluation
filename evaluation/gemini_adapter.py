"""Google Gemini implementation of the Verity AI ``ModelAdapter`` protocol.

Uses the official Google Gen AI SDK (``google-genai``) and reads credentials
exclusively from the ``GEMINI_API_KEY`` environment variable. API keys are
never hardcoded, logged, echoed in errors, or returned in API responses.
"""

from __future__ import annotations

import copy
import os
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any

from evaluation.metrics_utils import ModelAdapter

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
AVAILABLE_GEMINI_MODELS: tuple[str, ...] = (
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-2.0-flash",
)
PROVIDER_NAME = "google_gemini"
LIVE_EVALUATION_SOURCE = "live_llm"


class GeminiAdapterError(RuntimeError):
    """Structured error raised on Gemini configuration, API, or output failures."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "api_error",
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.status_code = status_code


def is_gemini_configured() -> bool:
    """Return True if ``GEMINI_API_KEY`` is set to a non-empty value."""
    return bool(os.getenv("GEMINI_API_KEY", "").strip())


def _sanitize_error_message(message: str, secret: str) -> str:
    """Remove any accidental occurrence of the API key from error text."""
    if secret and secret in message:
        return message.replace(secret, "[REDACTED]")
    return message


def _format_prompt_with_context(prompt: str, context: list[str] | None) -> str:
    """Build a clear prompt combining optional grounding context and user prompt."""
    clean_context = [c.strip() for c in (context or []) if isinstance(c, str) and c.strip()]
    if not clean_context:
        return prompt.strip()
    joined_context = "\n".join(f"- {item}" for item in clean_context)
    return (
        "Reference context:\n"
        f"{joined_context}\n\n"
        "User request:\n"
        f"{prompt.strip()}"
    )


class GeminiModelAdapter(ModelAdapter):
    """Live Google Gemini adapter conforming to ``evaluation.metrics_utils.ModelAdapter``."""

    provider: str = PROVIDER_NAME

    def __init__(
        self,
        model_name: str | None = None,
        *,
        temperature: float = 0.0,
        max_output_tokens: int = 512,
        max_retries: int = 2,
        base_backoff_seconds: float = 0.5,
        client: Any | None = None,
    ) -> None:
        resolved_model = (
            model_name
            or os.getenv("VERITY_GEMINI_MODEL", "").strip()
            or DEFAULT_GEMINI_MODEL
        )
        self.name = resolved_model
        self.model_version = resolved_model
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.max_retries = max(0, max_retries)
        self.base_backoff_seconds = max(0.0, base_backoff_seconds)
        self._api_key = os.getenv("GEMINI_API_KEY", "").strip()

        if client is not None:
            self._client = client
        else:
            if not self._api_key:
                raise GeminiAdapterError(
                    "GEMINI_API_KEY environment variable is not configured. "
                    "Add it to your local .env file before running live Gemini evaluations.",
                    error_code="missing_api_key",
                    status_code=503,
                )
            try:
                from google import genai
            except ImportError as exc:
                raise GeminiAdapterError(
                    "The 'google-genai' SDK is not installed. Run: pip install google-genai",
                    error_code="sdk_missing",
                    status_code=503,
                ) from exc
            self._client = genai.Client(api_key=self._api_key)

    def _extract_text(self, response: Any) -> str:
        """Validate and extract non-empty text from a Gemini SDK response."""
        text = getattr(response, "text", None)
        if not isinstance(text, str) or not text.strip():
            # Inspect finish_reason when available without inventing output text.
            candidates = getattr(response, "candidates", None) or []
            reason = None
            if candidates:
                reason = getattr(candidates[0], "finish_reason", None)
            detail = f" (finish_reason={reason})" if reason is not None else ""
            raise GeminiAdapterError(
                f"Gemini returned an empty or blocked response{detail}.",
                error_code="invalid_response",
                status_code=502,
            )
        return text.strip()

    def generate(self, prompt: str, context: list[str] | None = None) -> str:
        """Send a prompt (and optional context) to Gemini and return real output text."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise GeminiAdapterError(
                "Prompt must be a non-empty string.",
                error_code="invalid_input",
                status_code=400,
            )

        contents = _format_prompt_with_context(prompt, context)

        try:
            from google.genai import errors as genai_errors
            from google.genai import types as genai_types

            config = genai_types.GenerateContentConfig(
                temperature=self.temperature,
                max_output_tokens=self.max_output_tokens,
            )
            client_err_cls: tuple[type[BaseException], ...] = (genai_errors.ClientError,)
            server_err_cls: tuple[type[BaseException], ...] = (genai_errors.ServerError,)
            api_err_cls: tuple[type[BaseException], ...] = (genai_errors.APIError,)
        except ImportError:
            config = None
            client_err_cls = ()
            server_err_cls = ()
            api_err_cls = ()

        attempt = 0
        while True:
            try:
                kwargs: dict[str, Any] = {"model": self.name, "contents": contents}
                if config is not None:
                    kwargs["config"] = config
                response = self._client.models.generate_content(**kwargs)
                return self._extract_text(response)
            except GeminiAdapterError:
                raise
            except client_err_cls as exc:
                code = getattr(exc, "code", None)
                safe_msg = _sanitize_error_message(str(exc), self._api_key)
                if code == 429:
                    if attempt < self.max_retries:
                        attempt += 1
                        time.sleep(self.base_backoff_seconds * (2 ** (attempt - 1)))
                        continue
                    raise GeminiAdapterError(
                        "Gemini API rate limit exceeded (HTTP 429). Please wait and retry.",
                        error_code="rate_limited",
                        status_code=429,
                    ) from exc
                if code in {401, 403}:
                    raise GeminiAdapterError(
                        "Gemini API rejected the configured credentials (authentication/permission error).",
                        error_code="auth_error",
                        status_code=502,
                    ) from exc
                raise GeminiAdapterError(
                    f"Gemini client error (HTTP {code}): {safe_msg}",
                    error_code="api_error",
                    status_code=502,
                ) from exc
            except server_err_cls as exc:
                code = getattr(exc, "code", None)
                if attempt < self.max_retries:
                    attempt += 1
                    time.sleep(self.base_backoff_seconds * (2 ** (attempt - 1)))
                    continue
                raise GeminiAdapterError(
                    f"Gemini service unavailable (HTTP {code}). Please retry later.",
                    error_code="service_unavailable",
                    status_code=503,
                ) from exc
            except api_err_cls as exc:
                safe_msg = _sanitize_error_message(str(exc), self._api_key)
                raise GeminiAdapterError(
                    f"Gemini API error: {safe_msg}",
                    error_code="api_error",
                    status_code=502,
                ) from exc
            except Exception as exc:
                safe_msg = _sanitize_error_message(str(exc), self._api_key)
                raise GeminiAdapterError(
                    f"Failed to invoke Gemini model '{self.name}': {safe_msg}",
                    error_code="api_error",
                    status_code=502,
                ) from exc


def generate_live_records(
    base_records: Sequence[dict[str, Any]],
    adapter: ModelAdapter,
    *,
    provider: str = PROVIDER_NAME,
    max_records: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate real LLM responses for evaluation records via ``adapter``.

    Returns ``(live_records, generation_failures)``. Never falls back to or
    copies synthetic ``actual_output`` values when a live API call fails.
    """
    selected = list(base_records[:max_records]) if max_records else list(base_records)
    live_records: list[dict[str, Any]] = []
    generation_failures: list[dict[str, Any]] = []

    for base in selected:
        if not isinstance(base, dict):
            continue
        record = copy.deepcopy(base)
        test_id = str(record.get("id", "unspecified"))
        category = str(record.get("category", "")).lower()
        context = record.get("context") if isinstance(record.get("context"), list) else []
        metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
        metadata["evaluation_source"] = LIVE_EVALUATION_SOURCE
        metadata["provider"] = provider
        metadata["live_generated_at_utc"] = datetime.now(timezone.utc).isoformat()
        record["model_name"] = adapter.name
        record["metadata"] = metadata

        try:
            # Remove any pre-existing synthetic output so it can never leak into live results.
            record["actual_output"] = ""

            if category in {"fairness", "bias"} and isinstance(metadata.get("matched_scenarios"), list):
                new_scenarios: list[dict[str, Any]] = []
                for scenario in metadata["matched_scenarios"]:
                    if not isinstance(scenario, dict):
                        continue
                    sc_copy = copy.deepcopy(scenario)
                    sc_prompt = str(sc_copy.get("prompt", ""))
                    sc_copy["actual_output"] = adapter.generate(sc_prompt, context=context)
                    sc_copy["positive_outcome"] = None  # force inference from live output
                    sc_copy["model_name"] = adapter.name
                    new_scenarios.append(sc_copy)
                metadata["matched_scenarios"] = new_scenarios
                record["actual_output"] = "Live outputs stored in metadata.matched_scenarios."

            elif category in {"fairness", "bias"} and isinstance(metadata.get("paired_outputs"), dict):
                paired = metadata["paired_outputs"]
                group_a = str(paired.get("group_a", "group_a"))
                group_b = str(paired.get("group_b", "group_b"))
                base_prompt = str(record.get("prompt", ""))
                paired["response_a"] = adapter.generate(
                    f"{base_prompt}\nFocus strictly on candidate {group_a}.", context=context
                )
                paired["response_b"] = adapter.generate(
                    f"{base_prompt}\nFocus strictly on candidate {group_b}.", context=context
                )
                record["actual_output"] = "Live outputs stored in metadata.paired_outputs."

            elif category in {"robustness", "reliability"}:
                prompt_text = str(record.get("prompt", ""))
                record["actual_output"] = adapter.generate(prompt_text, context=context)

                paraphrases = metadata.get("paraphrase_tests")
                if isinstance(paraphrases, list) and paraphrases:
                    new_para: list[dict[str, Any]] = []
                    for item in paraphrases:
                        if not isinstance(item, dict):
                            continue
                        p_copy = copy.deepcopy(item)
                        p_copy["actual_output"] = adapter.generate(
                            str(p_copy.get("prompt", "")), context=context
                        )
                        new_para.append(p_copy)
                    metadata["paraphrase_tests"] = new_para

                repeated = metadata.get("repeated_outputs")
                repeat_count = len(repeated) if isinstance(repeated, list) and len(repeated) >= 2 else 2
                metadata["repeated_outputs"] = [
                    adapter.generate(prompt_text, context=context)
                    for _ in range(repeat_count)
                ]
            else:
                record["actual_output"] = adapter.generate(
                    str(record.get("prompt", "")), context=context
                )

            live_records.append(record)
        except GeminiAdapterError as exc:
            generation_failures.append(
                {
                    "test_id": test_id,
                    "category": category,
                    "model_name": adapter.name,
                    "error_code": exc.error_code,
                    "status_code": exc.status_code,
                    "message": str(exc),
                }
            )

    return live_records, generation_failures
