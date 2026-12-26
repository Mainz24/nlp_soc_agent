"""Kaggle Benchmarks Model Proxy client for R22 incident-brief NLG.

OpenAI-compatible REST client over ``MODEL_PROXY_URL`` / ``MODEL_PROXY_API_KEY`` with
fallbacks: (1) env vars, (2) ``kaggle benchmarks auth -y`` subprocess writing ``.env``,
(3) ``kaggle_benchmarks`` SDK. Fails fast with a descriptive ``RuntimeError`` if no
auth path works. No third-party HTTP dependency (stdlib ``urllib`` only).
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from typing import Any, Callable

from soc_agent.nlg.brief import IncidentBrief, pick_flash_model

DEFAULT_TIMEOUT: float = 90.0
DEFAULT_MAX_COMPLETION_TOKENS: int = 800
DEFAULT_TEMPERATURE: float = 0.0
DEFAULT_NETWORK_RETRIES: int = 2

_ENV_URL = "MODEL_PROXY_URL"
_ENV_KEY = "MODEL_PROXY_API_KEY"
_ENV_MODELS = "LLMS_AVAILABLE"
_ENV_DEFAULT = "LLM_DEFAULT"


class ProxyError(RuntimeError):
    """Non-retryable proxy error (bad request / auth / schema)."""


class NetworkError(RuntimeError):
    """Retryable transport error (timeout / DNS / 5xx / 429)."""


def _default_run(cmd: Sequence[str], *, timeout: float = DEFAULT_TIMEOUT) -> Any:
    """Run ``kaggle benchmarks auth -y`` subprocess, ignoring its return code."""
    return subprocess.run(cmd, capture_output=True, timeout=timeout, check=False)


def _load_env_file(path: str = ".env") -> dict[str, str]:
    """Parse a simple ``KEY=value`` (optionally quoted) dotenv file."""
    out: dict[str, str] = {}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                out[key.strip()] = value.strip().strip('"').strip("'")
    except OSError:
        pass
    return out


def resolve_proxy_credentials(
    *,
    env: Mapping[str, str] | None = None,
    run: Callable[[Sequence[str]], Any] | None = None,
    dotenv_path: str = ".env",
) -> tuple[str, str] | None:
    """Resolve ``(base_url, api_key)`` from env, then ``kaggle benchmarks auth -y``.

    ``run`` is injected for testability (defaults to ``None`` = no subprocess attempt).
    Returns ``None`` when credentials cannot be obtained.
    """
    env = os.environ if env is None else env
    url = str(env.get(_ENV_URL) or "").strip()
    key = str(env.get(_ENV_KEY) or "").strip()
    if url and key:
        return url, key

    if run is not None:
        try:
            run(["kaggle", "benchmarks", "auth", "-y"])
        except Exception:
            pass
        from_env_file = _load_env_file(dotenv_path)
        url = from_env_file.get(_ENV_URL, url).strip()
        key = from_env_file.get(_ENV_KEY, key).strip()
        if url and key:
            return url, key

    return None


def _http_request(
    method: str,
    url: str,
    *,
    headers: Mapping[str, str],
    payload: Mapping[str, Any] | None = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> tuple[int, str]:
    """Perform an HTTP request and return ``(status, body_text)``.

    Raises ``NetworkError`` for retryable conditions and ``ProxyError`` for auth/bad-request.
    """
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=dict(headers), method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
            return int(getattr(resp, "status", 200) or 200), body
    except urllib.error.HTTPError as exc:
        code = int(exc.code)
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        if code == 429 or code >= 500:
            raise NetworkError(f"HTTP {code}: {body[:300]}") from exc
        raise ProxyError(f"HTTP {code}: {body[:300]}") from exc
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
        raise NetworkError(f"{type(exc).__name__}: {exc}") from exc


def _normalize_usage(usage: Mapping[str, Any] | None) -> dict[str, int] | None:
    """Normalize provider token usage to ``{prompt_tokens, completion_tokens, total_tokens}``."""
    if not usage:
        return None
    out: dict[str, int] = {}
    for src_key, dst_key in (
        ("prompt_tokens", "prompt_tokens"),
        ("input_tokens", "prompt_tokens"),
    ):
        if dst_key not in out and usage.get(src_key) is not None:
            out[dst_key] = int(usage[src_key])
    for src_key in ("completion_tokens", "output_tokens"):
        if "completion_tokens" not in out and usage.get(src_key) is not None:
            out["completion_tokens"] = int(usage[src_key])
    if usage.get("total_tokens") is not None:
        out["total_tokens"] = int(usage["total_tokens"])
    elif "prompt_tokens" in out and "completion_tokens" in out:
        out["total_tokens"] = out["prompt_tokens"] + out["completion_tokens"]
    return out or None


class KaggleProxyClient:
    """OpenAI-compatible client for the Kaggle Benchmarks Model Proxy.

    Resolves credentials + model id once and exposes ``complete(messages)`` returning
    ``(content, usage)``. Records the chosen ``auth_source`` and ``model_id``.
    """

    def __init__(
        self,
        *,
        model_id: str | None = None,
        temperature: float = DEFAULT_TEMPERATURE,
        max_completion_tokens: int = DEFAULT_MAX_COMPLETION_TOKENS,
        timeout: float = DEFAULT_TIMEOUT,
        network_retries: int = DEFAULT_NETWORK_RETRIES,
        base_url: str | None = None,
        api_key: str | None = None,
        env: Mapping[str, str] | None = None,
        run: Callable[[Sequence[str]], Any] | None = _default_run,
    ) -> None:
        self.temperature = float(temperature)
        self.max_completion_tokens = int(max_completion_tokens)
        self.timeout = float(timeout)
        self.network_retries = int(network_retries)
        self.model_id = model_id
        self.base_url: str | None = None
        self.api_key: str | None = None
        self.auth_source: str | None = None
        self._sdk: Any = None
        self._resolved_models: list[str] | None = None

        env = os.environ if env is None else env

        url = str(base_url or "").strip() or str(env.get(_ENV_URL) or "").strip()
        key = str(api_key or "").strip() or str(env.get(_ENV_KEY) or "").strip()
        if url and key:
            self.base_url, self.api_key = url, key
            self.auth_source = "explicit" if base_url else "env"
        else:
            creds = resolve_proxy_credentials(env=env, run=run)
            if creds:
                self.base_url, self.api_key = creds
                self.auth_source = "subprocess"
            else:
                self._try_sdk()

        if self.base_url is None and self._sdk is None:
            raise RuntimeError(
                "Could not obtain Kaggle Benchmarks Model Proxy credentials. Tried: "
                "1) MODEL_PROXY_URL / MODEL_PROXY_API_KEY environment variables, "
                "2) 'kaggle benchmarks auth -y' subprocess (reads .env), "
                "3) 'kaggle_benchmarks' SDK import. "
                "Attach KAGGLE_API_TOKEN to the kernel secrets and enable internet, "
                "or create the kernel as a Kaggle Benchmarks task."
            )

    def _try_sdk(self) -> None:
        """Attempt the ``kaggle_benchmarks`` SDK fallback (best effort)."""
        try:
            import kaggle_benchmarks as kbench  # type: ignore[import-not-found]
        except Exception:
            return
        self._sdk = kbench
        self.auth_source = "sdk"

    def list_models(self) -> list[str]:
        """Resolve available model ids from ``GET MODEL_PROXY_URL``, ``LLMS_AVAILABLE``, or the SDK."""
        if self._resolved_models is not None:
            return self._resolved_models

        if self.base_url and self.api_key:
            try:
                status, body = _http_request(
                    "GET",
                    self.base_url.rstrip("/"),
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    timeout=self.timeout,
                )
                data = json.loads(body)
                ids = [str(d.get("id")) for d in data.get("data", []) if d.get("id")]
                if ids:
                    self._resolved_models = ids
                    return ids
            except Exception:
                pass

        env_models = str(os.environ.get(_ENV_MODELS) or "").strip()
        if env_models:
            ids = [m.strip() for m in env_models.split(",") if m.strip()]
            if ids:
                self._resolved_models = ids
                return ids

        if self._sdk is not None:
            try:
                llms = getattr(self._sdk, "llms", None)
                if isinstance(llms, dict) and llms:
                    self._resolved_models = [str(k) for k in llms.keys()]
                    return self._resolved_models
            except Exception:
                pass

        raise RuntimeError(
            "Could not resolve any model IDs from GET MODEL_PROXY_URL, LLMS_AVAILABLE, or the SDK."
        )

    def resolve_model_id(self) -> str:
        """Pick (once) the cheapest flash-tier model, falling back to ``LLM_DEFAULT``."""
        if self.model_id:
            return self.model_id
        try:
            self.model_id = pick_flash_model(self.list_models())
        except RuntimeError:
            default = str(os.environ.get(_ENV_DEFAULT) or "").strip()
            if default:
                self.model_id = default
            else:
                raise
        return self.model_id

    def complete(self, messages: Sequence[Mapping[str, str]]) -> tuple[str, dict[str, int] | None]:
        """Send chat messages and return ``(content, usage)`` with network retries."""
        if self.base_url is None and self._sdk is not None:
            return self._complete_via_sdk(messages)

        model_id = self.resolve_model_id()
        schema = IncidentBrief.model_json_schema()
        payload = {
            "model": model_id,
            "messages": [dict(m) for m in messages],
            "temperature": self.temperature,
            "max_completion_tokens": self.max_completion_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "IncidentBrief",
                    "strict": True,
                    "schema": schema,
                },
            },
        }
        url = f"{self.base_url.rstrip('/')}/openapi/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        last_exc: NetworkError | None = None
        for attempt in range(self.network_retries + 1):
            try:
                _status, body = _http_request(
                    "POST",
                    url,
                    headers=headers,
                    payload=payload,
                    timeout=self.timeout,
                )
                data = json.loads(body)
                content = data["choices"][0]["message"]["content"]
                return content, _normalize_usage(data.get("usage"))
            except NetworkError as exc:
                last_exc = exc
                if attempt < self.network_retries:
                    time.sleep(2**attempt)
            except ProxyError:
                raise

        raise NetworkError(
            f"Chat completion failed after {self.network_retries + 1} attempt(s): {last_exc}"
        )

    def _complete_via_sdk(
        self, messages: Sequence[Mapping[str, str]]
    ) -> tuple[str, dict[str, int] | None]:
        """Best-effort SDK completion path (last resort)."""
        user_content = "\n\n".join(m["content"] for m in messages if m.get("role") != "system")
        model_id = self.resolve_model_id()
        llms = getattr(self._sdk, "llms", None)
        llm: Any = None
        if isinstance(llms, dict):
            llm = llms.get(model_id)
        if llm is None:
            llm = getattr(self._sdk, "llm", None)
        if llm is None:
            raise ProxyError("kaggle_benchmarks SDK exposes no 'llm'/'llms' prompt entrypoint.")

        try:
            result = llm.prompt(user_content)
        except Exception as exc:
            raise ProxyError(
                f"kaggle_benchmarks SDK prompt failed: {type(exc).__name__}: {exc}"
            ) from exc

        content = getattr(result, "text", None) or str(result)
        usage = None
        u = getattr(result, "usage", None)
        if u is not None:
            usage = _normalize_usage(
                {
                    "input_tokens": getattr(u, "input_tokens", None),
                    "output_tokens": getattr(u, "output_tokens", None),
                }
            )
        return content, usage
