import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import llm_inference as llm  # noqa: E402

#Ten fixed records in the same shape load_native_records() produces (no Azure or CSV needed)
RECORDS = [
    {"product_id": str(5877 + i), "category": "Smartphones", "brand": "Samsung",
     "price": price, "satisfaction": rating, "purchase_intent": intent}
    for i, (price, rating, intent) in enumerate([
        (870.40, 3, 1), (373.15, 1, 1), (2330.04, 5, 1), (660.13, 1, 0), (2647.02, 2, 0),
        (2723.06, 1, 0), (1997.92, 4, 1), (936.47, 4, 1), (1152.88, 1, 0), (2737.21, 2, 0)])
]
AGGREGATES, SUMMARY_CONTEXT = llm.build_summary_context(RECORDS)

GOOD_OUTPUT = {
    "key_findings": ["Mean satisfaction is 2.4/5 and 60% rated 1-2.", "Purchase intent rate is 50%."],
    "evidence_fields": ["mean_satisfaction", "low_satisfaction_share", "purchase_intent_rate"],
    "recommended_action": "Investigate the low-rated products before promoting the group.",
}


def with_findings(*findings):
    return {**GOOD_OUTPUT, "key_findings": list(findings)}


#JSON SCHEMA
def test_schema_is_strict_and_requires_the_three_keys():
    schema = llm.RESPONSE_SCHEMA["json_schema"]
    assert schema["strict"] is True
    assert set(schema["schema"]["required"]) == {"key_findings", "evidence_fields", "recommended_action"}
    assert schema["schema"]["additionalProperties"] is False


def test_evidence_fields_are_limited_to_known_fields():
    enum = llm.RESPONSE_SCHEMA["json_schema"]["schema"]["properties"]["evidence_fields"]["items"]["enum"]
    assert enum == llm.ALLOWED_FIELDS


#SUMMARY CONTEXT (truthful aggregates from native fields)
def test_summary_context_matches_the_records():
    assert AGGREGATES["record_count"] == 10
    assert AGGREGATES["mean_satisfaction"] == 2.4
    assert AGGREGATES["low_satisfaction_share"] == 0.6
    assert AGGREGATES["purchase_intent_rate"] == 0.5
    assert AGGREGATES["min_price"] == 373.15 and AGGREGATES["max_price"] == 2737.21
    assert "Samsung Smartphones" in SUMMARY_CONTEXT and "60% rated 1-2" in SUMMARY_CONTEXT


#GROUNDING RULES
def test_grounded_output_passes():
    assert llm.validate_output(GOOD_OUTPUT, RECORDS, AGGREGATES) == []


def test_invented_customer_quote_is_rejected():
    output = with_findings('A customer said "this phone is the best value I have ever had".', "Rated 2.4/5.")
    assert llm.validate_output(output, RECORDS, AGGREGATES)


def test_invented_sensor_measurement_is_rejected():
    output = with_findings("The sensor temperature reached 45 degrees.", "Rated 2.4/5.")
    assert llm.validate_output(output, RECORDS, AGGREGATES)


def test_number_not_in_evidence_is_rejected():
    output = with_findings("The mean price is 999.99 currency units.", "Rated 2.4/5.")
    errors = llm.validate_output(output, RECORDS, AGGREGATES)
    assert any("999.99" in error for error in errors)


def test_rounded_numbers_from_evidence_are_accepted():
    output = with_findings("The mean price is about 1643 currency units.", "Prices run from 373.15 to 2,737.21.")
    assert llm.validate_output(output, RECORDS, AGGREGATES) == []


def test_unknown_evidence_field_is_rejected():
    output = {**GOOD_OUTPUT, "evidence_fields": ["review_text"]}
    assert llm.validate_output(output, RECORDS, AGGREGATES)


def test_wrong_number_of_findings_is_rejected():
    assert llm.validate_output(with_findings("Only one finding."), RECORDS, AGGREGATES)


#PROMPT SCRIPT
def test_system_prompt_forbids_quotes_and_measurements():
    prompt = llm.SYSTEM_PROMPT.lower()
    assert "do not invent customer review quotations" in prompt
    assert "do not invent sensor measurements" in prompt


def test_prompt_script_retries_after_a_bad_answer(monkeypatch):
    #Fake Foundry client: first answer invents a quote, second answer is grounded
    replies = [json.dumps(with_findings('A customer said "great phone, five stars".', "Rated 2.4/5.")),
               json.dumps(GOOD_OUTPUT)]
    sent = []

    class FakeCompletions:
        def create(self, **kwargs):
            sent.append(kwargs)
            message = SimpleNamespace(content=replies.pop(0))
            return SimpleNamespace(choices=[SimpleNamespace(message=message)],
                                   usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5))

    class FakeClient:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr(llm, "AzureOpenAI", FakeClient)
    monkeypatch.setattr(llm, "AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com/")
    monkeypatch.setattr(llm, "AZURE_OPENAI_API_KEY", "test-key")

    result, attempts, usage, model = llm.summarise(RECORDS, AGGREGATES, SUMMARY_CONTEXT)
    assert result == GOOD_OUTPUT
    assert attempts == 2
    assert sent[0]["response_format"] == llm.RESPONSE_SCHEMA
    assert "failed validation" in sent[1]["messages"][-1]["content"]
