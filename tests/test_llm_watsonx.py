import sys
import types

import pytest

from core import config, llm, llm_watsonx
from core.errors import LLMError


@pytest.fixture(autouse=True)
def _watsonx(monkeypatch):
    monkeypatch.setattr(config, "LLM_BACKEND", "watsonx")
    monkeypatch.setattr(config, "WATSONX_API_KEY", "k")
    monkeypatch.setattr(config, "WATSONX_PROJECT_ID", "p")
    monkeypatch.setattr(llm_watsonx, "_model", None)


class FakeModel:
    def __init__(self, reply=None, error=None):
        self.reply, self.error, self.calls = reply, error, []

    def chat(self, messages, params):
        self.calls.append((messages, params))
        if self.error:
            raise self.error
        return self.reply


def _use(monkeypatch, model):
    monkeypatch.setattr(llm_watsonx, "_model", model)
    return model


def test_chat_returns_common_shape(monkeypatch):
    model = _use(monkeypatch, FakeModel({"choices": [{"message": {"content": " hi "}}],
                                         "usage": {"prompt_tokens": 7, "completion_tokens": 3}}))
    out = llm.chat([{"role": "user", "content": "x"}], max_tokens=50, temperature=0.1)
    assert out["content"] == "hi" and out["prompt_tokens"] == 7 and out["completion_tokens"] == 3
    assert "elapsed_s" in out
    assert model.calls[0][1]["max_tokens"] == 50 and model.calls[0][1]["temperature"] == 0.1


def test_chat_defaults_and_missing_usage(monkeypatch):
    model = _use(monkeypatch, FakeModel({"choices": [{"message": {"content": "ok"}}]}))
    out = llm.chat([])
    assert out["prompt_tokens"] == 0 and out["completion_tokens"] == 0
    assert model.calls[0][1]["max_tokens"] == config.LLM_MAX_TOKENS


@pytest.mark.parametrize("reply,match", [
    ({"choices": []}, "Unexpected"),
    ({"choices": [{"message": {"content": "  "}}]}, "empty"),
])
def test_bad_replies_raise(monkeypatch, reply, match):
    _use(monkeypatch, FakeModel(reply))
    with pytest.raises(LLMError, match=match):
        llm.chat([])


def test_sdk_errors_become_llm_error(monkeypatch):
    _use(monkeypatch, FakeModel(error=RuntimeError("429 rate limit")))
    with pytest.raises(LLMError, match="429"):
        llm.chat([])


def test_configured(monkeypatch):
    assert llm.configured() is True
    monkeypatch.setattr(config, "WATSONX_PROJECT_ID", "")
    assert llm.configured() is False
    monkeypatch.setattr(config, "WATSONX_PROJECT_ID", "p")
    monkeypatch.setattr(config, "WATSONX_API_KEY", "")
    assert llm.configured() is False


def test_missing_credentials_raise_before_importing_sdk(monkeypatch):
    monkeypatch.setattr(config, "WATSONX_API_KEY", "")
    with pytest.raises(LLMError, match="WATSONX_API_KEY"):
        llm.chat([])


def _fake_sdk(monkeypatch, model_cls):
    root = types.ModuleType("ibm_watsonx_ai")
    root.Credentials = lambda url, api_key: {"url": url, "api_key": api_key}
    models = types.ModuleType("ibm_watsonx_ai.foundation_models")
    models.ModelInference = model_cls
    monkeypatch.setitem(sys.modules, "ibm_watsonx_ai", root)
    monkeypatch.setitem(sys.modules, "ibm_watsonx_ai.foundation_models", models)


def test_client_is_built_once_from_config(monkeypatch):
    built = []

    class Model(FakeModel):
        def __init__(self, **kw):
            super().__init__({"choices": [{"message": {"content": "ok"}}]})
            built.append(kw)

    _fake_sdk(monkeypatch, Model)
    monkeypatch.setattr(config, "WATSONX_MODEL_ID", "ibm/granite-x")
    llm.chat([])
    llm.chat([])
    assert len(built) == 1
    assert built[0]["model_id"] == "ibm/granite-x" and built[0]["project_id"] == "p"
    assert built[0]["credentials"]["api_key"] == "k"


def test_client_creation_failure_is_llm_error(monkeypatch):
    def boom(**kw):
        raise ValueError("bad region")

    _fake_sdk(monkeypatch, boom)
    with pytest.raises(LLMError, match="bad region"):
        llm.chat([])


def test_missing_sdk_is_llm_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "ibm_watsonx_ai", None)
    with pytest.raises(LLMError, match="not installed"):
        llm.chat([])
