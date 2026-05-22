"""Provider-agnostic OpenAI-compatible LLM client with key rotation."""

from __future__ import annotations

import os
import random
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import httpx


class LLMError(RuntimeError):
    """Raised when LLM completion fails."""


class PromptTooLargeError(LLMError):
    """Raised when a provider rejects a prompt as too large."""


@dataclass
class _ProviderState:
    """In-memory provider token state."""

    keys: List[str]
    index: int = 0


class LLMClient:
    """OpenAI-compatible HTTP client for multiple providers.

    Includes key rotation support.
    """

    _ENV_BY_PROVIDER: Dict[str, str] = {
        "openrouter.ai": "OPENROUTER_API_KEYS",
        "together.ai": "TOGETHER_API_KEYS",
        "api.groq.com": "GROQ_API_KEYS",
        "generativelanguage.googleapis.com": "GOOGLE_API_KEYS",
        "api.mistral.ai": "MISTRAL_API_KEYS",
        "api.cohere.ai": "COHERE_API_KEYS",
        "api.together.ai": "TOGETHER_API_KEYS",
        "api.sarvam.ai": "SARVAM_API_KEYS",
        "api.artificialanalysis.ai": "ARTIFICIAL_API_KEYS",
    }

    def __init__(
        self,
        provider_url: str,
        timeout_seconds: float = 60.0,
        exam_mode: bool = False,
    ) -> None:
        """Create a provider-agnostic OpenAI-compatible client.

        Args:
            provider_url: Base provider URL ending before `/chat/completions`.
            timeout_seconds: Per-request HTTP timeout in seconds.
        """
        self.provider_url = provider_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        keys = self._load_keys_for_provider()
        self._provider_state = _ProviderState(
            keys=keys,
            index=random.randint(0, len(keys) - 1),
        )
        # per-key cooldown timestamps (epoch seconds).
        # Keys not present or <= now are usable.
        self._key_cooldowns: Dict[str, float] = {k: 0.0 for k in keys}
        # request counter for proactive round-robin rotation
        self._requests_per_key: Dict[str, int] = {k: 0 for k in keys}
        self.exam_mode = exam_mode
        self._client = httpx.Client(timeout=timeout_seconds)

    def _load_keys_for_provider(self) -> List[str]:
        """Load comma-separated API keys for selected provider."""
        env_name = "OPENROUTER_API_KEYS"
        for host, mapped_env in self._ENV_BY_PROVIDER.items():
            if host in self.provider_url:
                env_name = mapped_env
                break

        raw = os.getenv(env_name, "").strip()
        keys = [k.strip() for k in raw.split(",") if k.strip()]
        if not keys:
            raise LLMError(
                f"No API keys configured in environment variable: {env_name}"
            )
        return keys

    def _current_key(self) -> str:
        """Return currently selected API key for the active provider."""
        return self._provider_state.keys[self._provider_state.index]

    def _select_key(self) -> str | None:
        """Select a key that is not currently in cooldown.

        Returns None when no key is available right now.
        """
        now = time.time()
        n = len(self._provider_state.keys)
        for offset in range(n):
            idx = (self._provider_state.index + offset) % n
            key = self._provider_state.keys[idx]
            if self._key_cooldowns.get(key, 0.0) <= now:
                # select this key
                self._provider_state.index = idx
                return key
        return None

    def _is_groq_provider(self) -> bool:
        """Return True when the configured provider is Groq."""
        return "api.groq.com" in self.provider_url

    def default_max_completion_tokens(self) -> int:
        """Return the provider-specific default completion budget."""
        if self._is_groq_provider():
            return 512
        return 2048

    def _rotate_key(self) -> None:
        """Advance provider key index in a circular fashion."""
        self._provider_state.index = (self._provider_state.index + 1) % len(
            self._provider_state.keys
        )

    def _proactive_rotate_key(self) -> None:
        """Advance to next key after a successful request (round-robin)."""
        self._rotate_key()
        new_idx = self._provider_state.index
        current_key = self._provider_state.keys[new_idx]
        num_keys = len(self._provider_state.keys)
        print(
            f"[KEY] Proactive rotation to key {new_idx + 1}/{num_keys} "
            f"({current_key[:10]}...) after successful request",
            file=sys.stderr,
        )

    def close(self) -> None:
        """Close the underlying HTTP client."""
        if hasattr(self, "_client"):
            self._client.close()

    def complete(
        self,
        messages: Sequence[Dict[str, str]],
        model: str,
        stop_sequences: Sequence[str],
        max_tokens: int,
    ) -> Tuple[str, int, int, float, int]:
        """Create a chat completion.

        Returns:
            (text, input_tokens, output_tokens, request_time_ms, retries)
        """
        endpoint = f"{self.provider_url}/chat/completions"
        effective_max_tokens = max_tokens
        if self._is_groq_provider():
            effective_max_tokens = min(effective_max_tokens, 512)

        # Sanitize stop sequences: avoid sequences that contain backticks or
        # other markers that would prematurely halt code generation.
        stop_list = [
            s
            for s in stop_sequences
            if "```" not in s and "Observation" not in s
        ]
        if len(stop_list) != len(stop_sequences):
            print(
                "[DEBUG] Removed aggressive stop sequences: "
                f"{set(stop_sequences) - set(stop_list)}"
            )

        payload: Dict[str, Any] = {
            "model": model,
            "messages": list(messages),
            "max_tokens": effective_max_tokens,
            "temperature": 0.2,
        }
        if stop_list:
            payload["stop"] = list(stop_list)

        retries = 0
        max_retries = 0 if getattr(self, "exam_mode", False) else 3
        last_error: str = "unknown"

        def _sleep_for_retry(
            resp: httpx.Response | None,
            attempt: int,
        ) -> None:
            """Pause briefly before retrying rate-limited requests."""
            retry_after = None
            if resp is not None:
                raw_retry_after = resp.headers.get("Retry-After", "").strip()
                if raw_retry_after:
                    try:
                        retry_after = float(raw_retry_after)
                    except ValueError:
                        retry_after = None

            if retry_after is None:
                retry_after = min(120.0, 5.0 * (2**attempt))

            print(
                f"[DEBUG] Rate limited (429). Attempt {attempt+1}/4. "
                f"Sleeping {retry_after}s..."
            )
            time.sleep(retry_after)

        while retries <= max_retries:
            started = time.perf_counter()
            # choose an available key (respecting per-key cooldowns)
            current_key = self._select_key()
            if current_key is None:
                if getattr(self, "exam_mode", False):
                    raise LLMError(
                        "No API key available "
                        "(all keys in cooldown) in exam mode"
                    )
                # no key available right now; back off briefly and retry
                time.sleep(min(5.0, 0.5 * (retries + 1)))
                retries += 1
                if retries > max_retries:
                    break
                continue

            headers = {
                "Authorization": f"Bearer {current_key}",
                "Content-Type": "application/json",
            }
            try:
                resp = self._client.post(
                    endpoint, json=payload, headers=headers
                )
                elapsed_ms = (time.perf_counter() - started) * 1000.0

                if (
                    resp.status_code in {400, 422}
                    and "stop" in payload
                    and "stop" in resp.text.lower()
                ):
                    print(
                        "[DEBUG] Provider rejected stop sequences; "
                        "retrying without stop."
                    )
                    payload.pop("stop", None)
                    continue

                if resp.status_code == 429:
                    last_error = "rate limit (429)"
                    retry_after = resp.headers.get("Retry-After", "?")
                    remaining = resp.headers.get(
                        "X-Ratelimit-Remaining-Requests", "?"
                    )
                    key_idx = self._provider_state.index
                    num_keys = len(self._provider_state.keys)
                    resp_text = resp.text[:200] if resp.text else ""
                    print(
                        f"[DEBUG] 429 on retry {retries}. "
                        f"Retry-After: {retry_after}, "
                        f"Remaining: {remaining}. "
                        f"Key: {key_idx}/{num_keys}. "
                        f"Body: {resp_text}"
                    )
                    # mark this key as temporarily unavailable
                    # for the Retry-After period
                    raw_retry = resp.headers.get("Retry-After", "")
                    try:
                        wait = (
                            float(raw_retry)
                            if raw_retry
                            else min(120.0, 5.0 * (2**retries))
                        )
                    except Exception:
                        wait = min(120.0, 5.0 * (2**retries))
                    self._key_cooldowns[current_key] = time.time() + wait
                    # In exam mode, do not retry
                    if getattr(self, "exam_mode", False):
                        raise LLMError(
                            "Rate limited and exam_mode enabled; "
                            "aborting request"
                        )
                    # otherwise rotate to the next key and retry after sleeping
                    _sleep_for_retry(resp, retries)
                    retries += 1
                    self._rotate_key()
                    continue

                if resp.status_code == 413:
                    raise PromptTooLargeError(
                        f"413 Request too large from {self.provider_url}: "
                        f"{resp.text[:500]}"
                    )

                resp.raise_for_status()
                data = resp.json()
                choice0 = data.get("choices", [{}])[0] if data else {}
                message = choice0.get("message", {}) if choice0 else {}
                content = message.get("content", "") if message else ""

                if isinstance(content, str):
                    text = content.strip()
                elif isinstance(content, list):
                    parts: List[str] = []
                    for item in content:
                        if isinstance(item, dict):
                            text_part = item.get("text", "")
                            if isinstance(text_part, str) and text_part:
                                parts.append(text_part)
                    text = "\n".join(parts).strip()
                else:
                    text = ""

                if not text and isinstance(choice0, dict):
                    raw_text = choice0.get("text", "")
                    if isinstance(raw_text, str):
                        text = raw_text.strip()

                usage = data.get("usage", {})
                input_tokens = int(usage.get("prompt_tokens", 0))
                output_tokens = int(usage.get("completion_tokens", 0))
                # Track request and proactively rotate to next key
                self._requests_per_key[current_key] += 1
                self._proactive_rotate_key()
                return text, input_tokens, output_tokens, elapsed_ms, retries
            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                last_error = str(exc)
                retries += 1
                if retries <= max_retries:
                    _sleep_for_retry(None, retries - 1)
                    self._rotate_key()
                    continue
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 413:
                    raise PromptTooLargeError(
                        f"413 Request too large from {self.provider_url}: "
                        f"{exc.response.text[:500]}"
                    ) from exc
                last_error = (
                    f"{exc.response.status_code}: {exc.response.text}"
                )
                retries += 1
                if retries <= max_retries:
                    if exc.response.status_code == 429:
                        _sleep_for_retry(exc.response, retries - 1)
                    self._rotate_key()
                    continue

            break

        raise LLMError(
            f"LLM completion failed after {retries} retries: {last_error}"
        )
