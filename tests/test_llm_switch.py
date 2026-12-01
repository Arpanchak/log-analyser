"""UI backend switch: override stored under DATA_DIR, .env stays the default."""
import json

import pytest

import app as app_module
from core import config, llm, service
from core.errors import AppError, LLMError
from tests.conftest import PYTEST_FAIL, cls, fake_llm


@pytest.fixture
def client():
    app_module.app.config["TESTING"] = True
    return app_module.app.test_client()


@pytest.fixture(autouse=True)
def env(monkeypatch):
    monkeypatch.setattr(config, "LLM_BACKEND", "bob_shell")
    monkeypatch.setattr(config, "WATSONX_API_KEY", "k")
    monkeypatch.setattr(config, "WATSONX_PROJECT_ID", "p")
    monkeypatch.setattr(config, "WATSONX_MODEL_ID", "ibm/granite-4-h-small")
    monkeypatch.setattr(config, "BOBSHELL_API_KEY", "")          # bob_shell not configured
    monkeypatch.setattr(config, "LLM_API_KEY", "")


def test_env_is_the_default_when_nothing_is_overridden():
    assert llm.override() == "" and llm.active_backend() == "bob_shell"


def test_set_backend_overrides_env_and_default_restores_it():
    assert llm.set_backend("watsonx") == "watsonx"
    assert llm.active_backend() == "watsonx" and llm.override() == "watsonx"
    assert llm.set_backend("default") == "bob_shell"
    assert llm.override() == ""
    llm.set_backend("")                                           # clearing twice is harmless


def test_unknown_or_unconfigured_backend_is_rejected():
    with pytest.raises(AppError, match="Unknown"):
        llm.set_backend("nope")
    with pytest.raises(AppError, match="BOBSHELL_API_KEY"):
        llm.set_backend("bob_shell")
    with pytest.raises(AppError, match="LLM_API_KEY"):
        llm.set_backend("http")
    assert llm.override() == ""


def test_corrupt_or_foreign_override_file_is_ignored():
    path = config.DATA_DIR / "llm-backend.json"
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    for text in ("{not json", json.dumps({"backend": "evil"}), json.dumps([1])):
        path.write_text(text, encoding="utf-8")
        assert llm.override() == "" and llm.active_backend() == "bob_shell"


def test_chat_and_configured_follow_the_override(monkeypatch):
    seen = []
    monkeypatch.setattr("core.llm_watsonx.chat", lambda m, mt, t: seen.append("wx") or {"content": "x"})
    monkeypatch.setattr("core.llm_bob.chat", lambda m, mt, t: seen.append("bob") or {"content": "x"})
    monkeypatch.setattr("core.llm_bob.find_bob", lambda: "")
    assert llm.configured() is False
    llm.set_backend("watsonx")
    assert llm.configured() is True
    llm.chat([])
    llm.set_backend("default")
    llm.chat([])
    assert seen == ["wx", "bob"]


def test_backends_listing_has_hints_and_models():
    by_id = {b["id"]: b for b in llm.backends()}
    assert by_id["watsonx"]["configured"] is True and by_id["watsonx"]["model"] == "ibm/granite-4-h-small"
    assert by_id["watsonx"]["hint"] == ""
    assert by_id["bob_shell"]["configured"] is False and "BOBSHELL_API_KEY" in by_id["bob_shell"]["hint"]


def test_status_and_switch_endpoints(client):
    s = client.get("/api/status").get_json()
    assert s["llm_backend"] == "bob_shell" and s["llm_overridden"] is False
    assert s["llm_env_backend"] == "bob_shell" and s["llm_configured"] is False

    s = client.post("/api/llm-backend", json={"backend": "watsonx"}).get_json()
    assert s["llm_backend"] == "watsonx" and s["llm_overridden"] is True
    assert s["llm_env_backend"] == "bob_shell" and s["llm_configured"] is True
    assert s["llm_backend_label"] == "watsonx.ai" and s["llm_model"] == "ibm/granite-4-h-small"

    bad = client.post("/api/llm-backend", json={"backend": "bob_shell"})
    assert bad.status_code == 400 and "not configured" in bad.get_json()["error"]
    assert client.get("/api/status").get_json()["llm_backend"] == "watsonx"      # unchanged

    s = client.post("/api/llm-backend", json={"backend": "default"}).get_json()
    assert s["llm_backend"] == "bob_shell" and s["llm_overridden"] is False


def test_case_records_the_backend_that_analysed_it(monkeypatch, project):
    fake_llm(monkeypatch, [cls()])
    llm.set_backend("watsonx")
    run = service.submit_log("shop", PYTEST_FAIL, "ci.log")
    case = service.analyse_failure(run["id"], "tests/test_a.py::test_boom")
    assert case["llm"] == {"backend": "watsonx", "model": "ibm/granite-4-h-small"}
    assert case["history"][0]["backend"] == "watsonx"


def test_chat_still_surfaces_llm_errors_for_the_active_backend(monkeypatch):
    llm.set_backend("watsonx")
    monkeypatch.setattr("core.llm_watsonx._model", None)
    monkeypatch.setattr(config, "WATSONX_API_KEY", "")
    with pytest.raises(LLMError, match="WATSONX_API_KEY"):
        llm.chat([])
