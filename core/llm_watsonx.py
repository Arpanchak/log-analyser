"""watsonx.ai backend (LLM_BACKEND=watsonx). Same contract as llm_bob / the HTTP client:
`chat()` returns {content, prompt_tokens, completion_tokens, elapsed_s} and raises LLMError.

One `ModelInference` is created lazily and shared by all threads (parallel analysis calls `chat()` concurrently).
"""
import threading
import time

from core import config
from core.errors import LLMError

_model = None
_lock = threading.Lock()


def configured() -> bool:
    return bool(config.WATSONX_API_KEY and config.WATSONX_PROJECT_ID)


def _client():
    global _model
    with _lock:
        if _model is not None:
            return _model
        if not configured():
            raise LLMError("WATSONX_API_KEY and WATSONX_PROJECT_ID must be set "
                           "(copy .env.example to .env and fill them in).")
        try:
            from ibm_watsonx_ai import Credentials
            from ibm_watsonx_ai.foundation_models import ModelInference
        except ImportError as exc:
            raise LLMError("The ibm-watsonx-ai package is not installed (pip install -r requirements.txt).") from exc
        try:
            _model = ModelInference(
                model_id=config.WATSONX_MODEL_ID,
                credentials=Credentials(url=config.WATSONX_URL, api_key=config.WATSONX_API_KEY),
                project_id=config.WATSONX_PROJECT_ID)
        except Exception as exc:               # SDK raises its own error types (auth, region, model id)
            raise LLMError(f"Could not connect to watsonx.ai: {exc}") from exc
        return _model


def chat(messages: list[dict], max_tokens: int | None = None, temperature: float = 0.2) -> dict:
    model = _client()
    params = {"max_tokens": max_tokens or config.LLM_MAX_TOKENS, "temperature": temperature,
              "time_limit": config.LLM_TIMEOUT_S * 1000}
    started = time.perf_counter()
    try:
        data = model.chat(messages=messages, params=params)
    except Exception as exc:                   # network, auth, rate limit, bad model: all surface as LLMError
        raise LLMError(f"watsonx.ai request failed: {exc}") from exc

    try:
        content = (data["choices"][0]["message"]["content"] or "").strip()
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise LLMError(f"Unexpected watsonx.ai response: {str(data)[:300]}") from exc
    if not content:
        raise LLMError("watsonx.ai returned an empty reply.")

    usage = data.get("usage") or {}
    return {"content": content,
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "elapsed_s": round(time.perf_counter() - started, 2)}
