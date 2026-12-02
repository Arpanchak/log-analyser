"""The patch guard: a patch must fix the cause, not make a test pass by weakening it."""
import pytest

from core import kb, patcher, service
from core.errors import PatchError
from tests.conftest import PYTEST_PASS, cls, fake_llm

TEST_ID = "tests/test_a.py::test_boom"
FAILING = f"{TEST_ID} FAILED\n=== FAILURES ===\n___ test_boom ___\nE assert 0 == 1\n"

# The patch from the real ocs-quota case: the expected 6.0 became whatever the test itself computed.
JAVA_REWRITTEN = (
    '        assertEquals(6.0, usedAfterDeletion, 1e-6,\n'
    '                "K8s ResourceQuota status.used not updated after PVC deletion");',
    '        assertEquals(10.0, usedAfterDeletion, 1e-6,\n'
    '                "parseQuantityGib mismatch");')


def block(old, new):
    return f"<<<OLD\n{old}\n|||\n{new}\n>>>NEW"


@pytest.mark.parametrize("old,new,reason", [
    ("    @Test\n    void t() {", '    @Test\n    @Disabled("never passes")\n    void t() {', "disables or skips"),
    ("def test_x():\n    pass", "@pytest.mark.skip\ndef test_x():\n    pass", "disables or skips"),
    ("def test_x():\n    pass", "@pytest.mark.xfail\ndef test_x():\n    pass", "disables or skips"),
    ("def test_x():\n    run()", "def test_x():\n    pytest.skip('later')\n    run()", "disables or skips"),
    ("func TestX(t *testing.T) {\n\trun()", "func TestX(t *testing.T) {\n\tt.Skip(\"no\")\n\trun()", "disables or skips"),
    ("    assertEquals(6.0, used);\n    run();", "    run();", "removes an assertion"),
    ("    assert total == 5\n    run()", "    run()", "removes an assertion"),
    ("    if got != 5 {\n\tt.Errorf(\"bad\")\n\t}", "    if got != 5 {\n\t}", "removes an assertion"),
])
def test_review_blocks_weakening_patches(old, new, reason):
    blocking, _ = patcher.review([(old, new)])
    assert blocking and reason in blocking[0]


def test_review_flags_a_rewritten_expected_value_as_a_warning():
    blocking, warnings = patcher.review([JAVA_REWRITTEN])
    assert blocking == [] and warnings and "expected value" in warnings[0]
    assert patcher.review([("assert total == 5", "assert total == 7")])[1]
    assert patcher.review([('assertEquals("a", x)', 'assertEquals("b", x)')])[1]


@pytest.mark.parametrize("old,new", [
    ("    return s * (1 - d) * (1 - d)", "    return s * (1 - d)"),                          # a real code fix
    ("    assertEquals(6.0, used);", "    assertEquals(6.0, used);\n    assertEquals(0, left);"),   # adds a check
    ("    assertEquals(6.0, used);", "    assertEquals(6.0, quota.used());"),             # same value, other actual
    ("def test_x():\n    assert f() == 1", "def test_x():\n    x = setup()\n    assert f() == 1"),
    ("@pytest.mark.skip\ndef test_x():\n    pass", "def test_x():\n    pass"),                # un-skipping is fine
])
def test_review_allows_honest_fixes(old, new):
    assert patcher.review([(old, new)]) == ([], [])


def test_generation_refuses_a_patch_that_disables_a_test(project, monkeypatch):
    fake_llm(monkeypatch, [cls(), block("    s = 1", "    s = 1  # pytest.skip('x')\n    pytest.skip('x')")])
    run = service.submit_log("shop", f"{TEST_ID} FAILED\nE boom\n", "a.log")
    case = service.analyse_failure(run["id"], TEST_ID)
    with pytest.raises(PatchError, match="Patch refused.*skips a test"):
        service.generate_patch(case["id"])
    assert service.get_case(case["id"]).get("patch") is None


def test_changed_expected_value_is_a_warning_and_never_verifies(project, isolated, monkeypatch):
    path = isolated / "shop" / "pricing.py"
    path.write_text("def check():\n    assert total == 6\n    return 1\n", encoding="utf-8")
    fake_llm(monkeypatch, [cls(), block("    assert total == 6", "    assert total == 10")])
    run = service.submit_log("shop", FAILING, "a.log")
    case = service.analyse_failure(run["id"], TEST_ID)
    patched = service.generate_patch(case["id"])
    assert patched["patch"]["warnings"] and "expected value" in patched["patch"]["warnings"][0]

    done = service.submit_rerun(case["id"], PYTEST_PASS)
    assert done["rerun"]["status"] == "passed"                              # CI really passed ...
    assert [e["status"] for e in kb.list_entries("shop")] == ["suggested"]  # ... but it is not "verified"
    assert kb.reusable(kb.search("shop", case["signature"])) is None        # so it is never replayed


def test_honest_fix_is_still_verified(project, monkeypatch):
    fake_llm(monkeypatch, [cls(), block("    return s * (1 - d) * (1 - d)", "    return s * (1 - d)")])
    run = service.submit_log("shop", FAILING, "a.log")
    case = service.analyse_failure(run["id"], TEST_ID)
    assert service.generate_patch(case["id"])["patch"]["warnings"] == []
    service.submit_rerun(case["id"], PYTEST_PASS)
    assert [e["status"] for e in kb.list_entries("shop")] == ["verified"]


def test_kb_replay_of_a_flagged_fix_falls_back_to_the_llm(project, isolated, monkeypatch):
    path = isolated / "shop" / "pricing.py"
    path.write_text("def check():\n    assert total == 6\n    return 1\n", encoding="utf-8")
    # An entry saved before the guard existed: verified, with a stored patch that rewrites an assertion.
    run = service.submit_log("shop", FAILING, "a.log")
    signature = kb.signature_of(service.get_run(run["id"])["tests"][0]["reason"] or FAILING)
    kb.record("shop", signature, "old fix", "test_bug", "edit", "verified", "shop/pricing.py",
              [["    assert total == 6", "    assert total == 10"]])
    with pytest.raises(PatchError, match="human review"):
        patcher.replay(isolated, "shop/pricing.py", [["    assert total == 6", "    assert total == 10"]])


def test_prompt_tells_the_model_not_to_weaken_tests(project, monkeypatch):
    calls = fake_llm(monkeypatch, [cls(), block("    return s * (1 - d) * (1 - d)", "    return s * (1 - d)")])
    run = service.submit_log("shop", FAILING, "a.log")
    case = service.analyse_failure(run["id"], TEST_ID)
    service.generate_patch(case["id"])
    assert "Never delete or disable a test" in calls[-1][-1]["content"]
