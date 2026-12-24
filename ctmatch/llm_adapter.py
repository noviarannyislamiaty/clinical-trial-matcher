"""Optional LLM criteria extractor with a strict JSON schema and validation.

Two extractors share one interface (``extract(text) -> list[Rule]``):

* ``OfflineLLMExtractor`` - deterministic stand-in used for demos and tests.
  It emits the same JSON payload shape a real model would, built from the
  rule parser, so the schema-validation path is exercised end to end.
* ``AnthropicExtractor`` - optional real-provider adapter using the official
  ``anthropic`` Python SDK and structured outputs. It is NOT exercised against
  the live API in this repository's tests (no API key); tests use a fake client.

Every payload (offline or real) passes through ``validate_payload`` before it
can influence matching; invalid payloads fall back to the deterministic parser.
"""
from __future__ import annotations

import json
from typing import Optional

from .models import CRITERION_TYPES, LAB_UNITS, Criterion, Rule
from .parser import RuleParser

RULE_SCHEMA = {
    "type": "object",
    "properties": {
        "type": {"type": "string", "enum": list(CRITERION_TYPES)},
        "field": {"type": "string"},
        "op": {"type": "string", "enum": ["between", ">=", "<=", ">", "<", "==", "in", "any_of"]},
        "value": {"type": ["number", "boolean", "null"]},
        "value2": {"type": ["number", "null"]},
        "values": {"type": "array", "items": {"type": "string"}},
        "unit": {"type": ["string", "null"]},
    },
    "required": ["type", "field", "op", "value", "value2", "values", "unit"],
    "additionalProperties": False,
}

CRITERIA_JSON_SCHEMA = {
    "type": "object",
    "properties": {"rules": {"type": "array", "items": RULE_SCHEMA}},
    "required": ["rules"],
    "additionalProperties": False,
}

ALLOWED = {
    "age": ({"age"}, {"between", ">=", "<=", ">", "<"}),
    "ecog": ({"ecog"}, {"between", ">=", "<=", ">", "<"}),
    "lab": (set(LAB_UNITS), {"between", ">=", "<=", ">", "<"}),
    "sex": ({"sex"}, {"in"}),
    "diagnosis": ({"diagnosis"}, {"any_of"}),
    "medication": ({"medication"}, {"any_of"}),
    "pregnancy": ({"pregnant"}, {"=="}),
}

RANGES = {"age": (0, 120), "ecog": (0, 5)}

SYSTEM_PROMPT = (
    "You convert one clinical-trial eligibility criterion into structured rules. "
    "Use only these types: age, sex, lab, diagnosis, medication, ecog, pregnancy. "
    "Lab fields: " + ", ".join(sorted(LAB_UNITS)) + ". Use canonical units "
    "(platelets in x10^9/L, hemoglobin in g/dL). Diagnoses are ICD-10 code prefixes "
    "in 'values'; medications are lower-case generic names in 'values'. Sex uses op 'in' "
    "with values F and/or M. Pregnancy uses field 'pregnant', op '==', boolean value. "
    "If a criterion cannot be expressed with these types, return an empty rules list - "
    "never guess. Describe the condition literally; do not invert exclusion criteria."
)


class ValidationError(ValueError):
    pass


def validate_rule_dict(d: dict) -> Rule:
    if not isinstance(d, dict):
        raise ValidationError("rule must be an object")
    missing = [k for k in ("type", "field", "op") if k not in d]
    if missing:
        raise ValidationError(f"missing keys: {missing}")
    extra = set(d) - set(RULE_SCHEMA["properties"])
    if extra:
        raise ValidationError(f"unexpected keys: {sorted(extra)}")
    t, f, op = d["type"], d["field"], d["op"]
    if t not in ALLOWED:
        raise ValidationError(f"unknown type {t!r}")
    fields, ops = ALLOWED[t]
    if f not in fields:
        raise ValidationError(f"field {f!r} not allowed for type {t}")
    if op not in ops:
        raise ValidationError(f"op {op!r} not allowed for type {t}")
    value, value2 = d.get("value"), d.get("value2")
    values = d.get("values") or []
    if not isinstance(values, list) or not all(isinstance(v, str) and v.strip() for v in values):
        raise ValidationError("values must be a list of non-empty strings")
    if op in ("between", ">=", "<=", ">", "<"):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValidationError("numeric op requires numeric value")
        if op == "between":
            if isinstance(value2, bool) or not isinstance(value2, (int, float)):
                raise ValidationError("between requires numeric value2")
            if value2 < value:
                raise ValidationError("value2 must be >= value")
        lo, hi = RANGES.get(t, (0, 1e6))
        for x in (value, value2):
            if x is not None and not (lo <= x <= hi):
                raise ValidationError(f"value {x} outside plausible range for {t}")
    if op in ("any_of", "in") and not values:
        raise ValidationError(f"{op} requires non-empty values")
    if t == "sex" and not set(v.upper() for v in values) <= {"F", "M"}:
        raise ValidationError("sex values must be F/M")
    if t == "pregnancy" and not isinstance(value, bool):
        raise ValidationError("pregnancy value must be boolean")
    if t == "diagnosis":
        values = [v.upper() for v in values]
    if t == "medication":
        values = [v.lower() for v in values]
    if t == "sex":
        values = [v.upper() for v in values]
    unit = d.get("unit")
    if t == "lab":
        unit = LAB_UNITS[f]
    return Rule(t, f, op, float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else value,
                float(value2) if value2 is not None else None, tuple(values), unit)


def validate_payload(payload) -> list:
    """Validate an LLM payload (dict or JSON string). Raises ValidationError."""
    if isinstance(payload, (str, bytes)):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError as e:
            raise ValidationError(f"invalid JSON: {e}") from e
    if not isinstance(payload, dict) or set(payload) != {"rules"}:
        raise ValidationError("payload must be an object with exactly one key 'rules'")
    if not isinstance(payload["rules"], list):
        raise ValidationError("'rules' must be a list")
    return [validate_rule_dict(r) for r in payload["rules"]]


class OfflineLLMExtractor:
    """Deterministic stand-in for an LLM; returns schema-shaped JSON."""

    name = "offline-llm"

    def __init__(self):
        self._parser = RuleParser()

    def raw(self, text: str) -> str:
        return json.dumps({"rules": [r.to_dict() for r in self._parser.parse_text(text)]})

    def extract(self, text: str) -> list:
        return validate_payload(self.raw(text))


class AnthropicExtractor:
    """Real-provider adapter (Anthropic Messages API, structured outputs).

    Requires ``pip install anthropic`` and credentials (``ant auth login`` or
    ``ANTHROPIC_API_KEY``). A client can be injected for testing.
    """

    name = "anthropic"

    def __init__(self, client=None, model: str = "claude-opus-5-6", max_tokens: int = 4096):
        if client is None:
            import anthropic  # lazy: optional dependency

            client = anthropic.Anthropic()
        self.client = client
        self.model = model
        self.max_tokens = max_tokens

    def raw(self, text: str) -> str:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": f"Criterion: {text}"}],
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": CRITERIA_JSON_SCHEMA}},
        )
        if response.stop_reason != "end_turn":  # refusal, max_tokens, schema_enforcement_failed ...
            raise ValidationError(f"no usable output: stop_reason={response.stop_reason}")
        return next(b.text for b in reversed(response.content) if b.type == "text")

    def extract(self, text: str) -> list:
        return validate_payload(self.raw(text))


class HybridParser:
    """Use an LLM extractor when it yields valid rules, else the rule parser."""

    def __init__(self, extractor, fallback: Optional[RuleParser] = None):
        self.extractor = extractor
        self.fallback = fallback or RuleParser()
        self.stats = {"llm_ok": 0, "fallback": 0, "errors": []}

    @property
    def name(self) -> str:
        return f"hybrid({self.extractor.name})"

    def parse_text(self, text: str) -> list:
        try:
            rules = self.extractor.extract(text)
            self.stats["llm_ok"] += 1
            return rules
        except Exception as e:  # noqa: BLE001 - any provider/validation failure falls back
            self.stats["fallback"] += 1
            self.stats["errors"].append(str(e))
            return self.fallback.parse_text(text)

    def parse_criterion(self, cid: str, kind: str, text: str) -> Criterion:
        try:
            rules = self.extractor.extract(text)
            self.stats["llm_ok"] += 1
            parser = self.extractor.name
        except Exception as e:  # noqa: BLE001
            self.stats["fallback"] += 1
            self.stats["errors"].append(str(e))
            rules = self.fallback.parse_text(text)
            parser = "rule(fallback)"
        return Criterion(id=cid, kind=kind, text=text, rules=rules, parser=parser)
