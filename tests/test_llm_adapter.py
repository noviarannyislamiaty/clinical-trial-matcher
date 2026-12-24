import json
from types import SimpleNamespace

import pytest

from ctmatch.llm_adapter import (CRITERIA_JSON_SCHEMA, AnthropicExtractor, HybridParser, OfflineLLMExtractor,
                                 ValidationError, validate_payload, validate_rule_dict)
from ctmatch.parser import RuleParser


def rule(**kw):
    base = {"type": "lab", "field": "hba1c", "op": ">=", "value": 7.0, "value2": None, "values": [], "unit": "%"}
    base.update(kw)
    return base


def test_schema_is_strict():
    assert CRITERIA_JSON_SCHEMA["additionalProperties"] is False
    item = CRITERIA_JSON_SCHEMA["properties"]["rules"]["items"]
    assert item["additionalProperties"] is False and set(item["required"]) == set(item["properties"])


def test_valid_payload_roundtrip():
    rules = validate_payload({"rules": [rule()]})
    assert rules[0].field == "hba1c" and rules[0].value == 7.0


def test_valid_payload_from_json_string():
    assert len(validate_payload(json.dumps({"rules": [rule(), rule(field="egfr", op="<", value=30)]}))) == 2


def test_empty_rules_allowed():
    assert validate_payload({"rules": []}) == []


@pytest.mark.parametrize("payload", [
    "not json", {"rule": []}, {"rules": {}}, {"rules": [], "extra": 1}, [],
])
def test_bad_envelopes(payload):
    with pytest.raises(ValidationError):
        validate_payload(payload)


@pytest.mark.parametrize("bad", [
    rule(type="vitals"),
    rule(field="glucose"),
    rule(op="~"),
    rule(value="seven"),
    rule(value=True),
    rule(op="between", value=10, value2=7),
    rule(op="between", value2=None),
    rule(type="age", field="age", value=250),
    rule(type="ecog", field="ecog", value=9),
    rule(type="sex", field="sex", op="in", value=None, values=["X"]),
    rule(type="pregnancy", field="pregnant", op="==", value=1),
    rule(type="diagnosis", field="diagnosis", op="any_of", value=None, values=[]),
    rule(type="medication", field="medication", op="any_of", value=None, values=[""]),
    {**rule(), "confidence": 0.9},
    {"type": "lab", "op": ">="},
])
def test_invalid_rules_rejected(bad):
    with pytest.raises(ValidationError):
        validate_rule_dict(bad)


def test_normalization_of_values():
    r = validate_rule_dict(rule(type="diagnosis", field="diagnosis", op="any_of", value=None, values=["e11"]))
    assert r.values == ("E11",)
    r = validate_rule_dict(rule(type="medication", field="medication", op="any_of", value=None, values=["Metformin"]))
    assert r.values == ("metformin",)


def test_lab_unit_forced_canonical():
    assert validate_rule_dict(rule(unit="mmol/mol")).unit == "%"


def test_offline_extractor_matches_rule_parser():
    text = "HbA1c between 7.0% and 10.5% and age 18-75 years"
    assert OfflineLLMExtractor().extract(text) == RuleParser().parse_text(text)


def test_offline_raw_is_schema_shaped():
    data = json.loads(OfflineLLMExtractor().raw("Pregnant women"))
    assert set(data) == {"rules"} and data["rules"][0]["field"] == "pregnant"


class FakeClient:
    def __init__(self, text, stop_reason="end_turn"):
        self.calls = []
        self._text, self._stop = text, stop_reason
        self.messages = self

    def create(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(stop_reason=self._stop, content=[SimpleNamespace(type="text", text=self._text)])


def test_anthropic_adapter_with_fake_client():
    fc = FakeClient(json.dumps({"rules": [rule(field="egfr", op=">=", value=45)]}))
    rules = AnthropicExtractor(client=fc).extract("eGFR >= 45")
    assert rules[0].field == "egfr"
    call = fc.calls[0]
    assert call["model"] == "claude-opus-5-6"
    assert call["output_config"]["format"]["schema"] is CRITERIA_JSON_SCHEMA


def test_anthropic_adapter_rejects_non_end_turn():
    with pytest.raises(ValidationError):
        AnthropicExtractor(client=FakeClient("{}", stop_reason="refusal")).extract("x")


def test_hybrid_uses_llm_when_valid():
    fc = FakeClient(json.dumps({"rules": [rule()]}))
    hp = HybridParser(AnthropicExtractor(client=fc))
    c = hp.parse_criterion("X-I1", "inclusion", "HbA1c >= 7%")
    assert c.parser == "anthropic" and hp.stats["llm_ok"] == 1


def test_hybrid_falls_back_on_invalid_output():
    hp = HybridParser(AnthropicExtractor(client=FakeClient('{"rules": [{"type": "lab"}]}')))
    c = hp.parse_criterion("X-I1", "inclusion", "eGFR < 30 mL/min/1.73m2")
    assert c.parser == "rule(fallback)" and c.rules[0].field == "egfr" and hp.stats["fallback"] == 1
    assert hp.parse_text("ALT > 100 U/L")[0].field == "alt"
