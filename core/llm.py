"""LLM entry point. `chat()` dispatches to Bob Shell (default), watsonx.ai or an OpenAI-compatible HTTP endpoint,
selected by LLM_BACKEND (`bob_shell` | `watsonx` | `http`). Every caller uses `llm.chat()`."""
import json
import time

import httpx

from core import config
from core.errors import AppError, LLMError

BACKENDS = {"bob_shell": "Bob Shell", "watsonx": "watsonx.ai", "http": "HTTP (OpenAI-compatible)"}
_OVERRIDE_FILE = "llm-backend.json"


def _override_path():
    return config.DATA_DIR / _OVERRIDE_FILE


def override() -> str:
    """Backend chosen in the UI ('' if none). Stored under DATA_DIR so every process (web workers, MCP) sees it."""
    try:
        name = json.loads(_override_path().read_text(encoding="utf-8")).get("backend", "")
    except (OSError, ValueError, AttributeError):
        return ""
    return name if name in BACKENDS else ""


def active_backend() -> str:
    """The UI override if set, otherwise LLM_BACKEND from .env."""
    return override() or config.LLM_BACKEND


def set_backend(name: str) -> str:
    """Override the .env backend ('' or 'default' clears the override). Returns the active backend."""
    if name in ("", "default"):
        _override_path().unlink(missing_ok=True)
        return active_backend()
    if name not in BACKENDS:
        raise AppError(f"Unknown LLM backend '{name}'. Choose one of: {', '.join(BACKENDS)}.")
    if not configured(name):
        raise AppError(f"{BACKENDS[name]} is not configured: {_missing(name)}")
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    _override_path().write_text(json.dumps({"backend": name}), encoding="utf-8")
    return name


def model_of(name: str) -> str:
    return {"watsonx": config.WATSONX_MODEL_ID, "http": config.LLM_MODEL}.get(name, "")


def _missing(name: str) -> str:
    if name == "watsonx":
        return "set WATSONX_API_KEY and WATSONX_PROJECT_ID in .env."
    if name == "http":
        return "set LLM_API_KEY in .env."
    return "set BOBSHELL_API_KEY in .env and install the 'bob' CLI."


def backends() -> list[dict]:
    """Every backend with whether it is usable, for the UI."""
    return [{"id": n, "label": label, "configured": configured(n), "model": model_of(n),
             "hint": "" if configured(n) else _missing(n)} for n, label in BACKENDS.items()]


def _headers() -> dict:
    key = config.LLM_API_KEY
    if not key:
        raise LLMError("LLM_API_KEY is not set (copy .env.example to .env and add a key).")
    style = config.LLM_AUTH_STYLE
    if style == "auto":
        style = "bearer" if key.startswith("gsk_") else "x-api-key"
    headers = {"Content-Type": "application/json"}
    if style == "bearer":
        headers["Authorization"] = f"Bearer {key}"
    else:
        headers["x-api-key"] = key
    return headers


def configured(name: str = "") -> bool:
    name = name or active_backend()
    if name == "http":
        return bool(config.LLM_API_KEY)
    if name == "watsonx":
        from core import llm_watsonx
        return llm_watsonx.configured()
    from core import llm_bob
    return bool(config.BOBSHELL_API_KEY and llm_bob.find_bob())


def chat(messages: list[dict], max_tokens: int | None = None, temperature: float = 0.2) -> dict:
    """Return {content, prompt_tokens, completion_tokens, elapsed_s}."""
    backend = active_backend()
    if backend == "watsonx":
        from core import llm_watsonx
        return llm_watsonx.chat(messages, max_tokens, temperature)
    if backend != "http":
        from core import llm_bob
        return llm_bob.chat(messages, max_tokens, temperature)
    return _http_chat(messages, max_tokens, temperature)


def _http_chat(messages: list[dict], max_tokens: int | None, temperature: float) -> dict:
    payload = {
        "model": config.LLM_MODEL,
        "messages": messages,
        "max_tokens": max_tokens or config.LLM_MAX_TOKENS,
        "temperature": temperature,
    }
    started = time.perf_counter()
    try:
        resp = httpx.post(config.LLM_API_BASE, headers=_headers(), json=payload,
                          timeout=config.LLM_TIMEOUT_S)
        resp.raise_for_status()
    except httpx.TimeoutException as exc:
        raise LLMError("LLM request timed out.") from exc
    except httpx.HTTPStatusError as exc:
        raise LLMError(f"LLM API error {exc.response.status_code}: {exc.response.text[:400]}") from exc
    except httpx.HTTPError as exc:
        raise LLMError(f"LLM request failed: {exc}") from exc

    try:
        data = resp.json()
        content = data["choices"][0]["message"]["content"].strip()
    except (ValueError, KeyError, IndexError, AttributeError) as exc:
        raise LLMError(f"Unexpected LLM response: {resp.text[:300]}") from exc

    usage = data.get("usage", {})
    return {
        "content": content,
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "elapsed_s": round(time.perf_counter() - started, 2),
    }
