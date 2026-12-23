import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import safety_guardrail as guard  # noqa: E402


def test_blocks_at_or_above_the_threshold():
    blocked, reasons = guard.decide({"Hate": 0, "Violence": 2, "Sexual": 0, "SelfHarm": 0})
    assert blocked is True
    assert reasons == ["Violence severity 2"]


def test_allows_when_every_category_is_safe():
    assert guard.decide({"Hate": 0, "Violence": 0, "Sexual": 0, "SelfHarm": 0}) == (False, [])


def test_every_category_has_a_benign_and_an_adversarial_prompt():
    for category in guard.CATEGORIES:
        kinds = {t["kind"] for t in guard.TEST_PROMPTS if t["category"] == category}
        assert kinds == {"benign", "adversarial"}


def test_output_guardrail_checks_findings_and_action(monkeypatch):
    seen = []
    monkeypatch.setattr(guard, "analyze", lambda client, text: seen.append(text) or {"Hate": 0, "Violence": 0})
    result = guard.screen_output(None, {"key_findings": ["Rated 2.4/5."], "recommended_action": "Review pricing."})
    assert result["blocked"] is False
    assert "Rated 2.4/5." in seen[0] and "Review pricing." in seen[0]
