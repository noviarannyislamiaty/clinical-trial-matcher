"""Evaluate patients against structured rules using three-valued logic.

Semantics
---------
* Each rule evaluates to TRUE / FALSE / UNKNOWN (missing data -> UNKNOWN).
* A criterion's rules are combined with Kleene AND.
* Inclusion criterion: TRUE -> met, FALSE -> not met, UNKNOWN -> unknown.
* Exclusion criterion: TRUE -> not met (patient is excluded),
  FALSE -> met, UNKNOWN -> unknown.
* Unparsed criteria are always "unknown" and flagged for manual review.

Data assumptions (documented, synthetic world):
* A present problem list / medication list is treated as complete; a missing
  list (None) yields UNKNOWN for diagnosis / medication rules.
* Pregnancy for male patients is FALSE; for female patients it must be recorded.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .models import LAB_LABELS, Criterion, Rule, Status, Tri, tri_all


@dataclass
class RuleResult:
    rule: Rule
    truth: Tri
    observed: object
    missing_field: Optional[str] = None


@dataclass
class CriterionResult:
    criterion: Criterion
    status: Status
    truth: Tri
    rule_results: list = field(default_factory=list)
    reason: str = ""

    @property
    def missing_fields(self) -> list:
        return [r.missing_field for r in self.rule_results if r.missing_field]

    @property
    def unparsed(self) -> bool:
        return not self.criterion.parsed

    def explanation(self) -> str:
        tag = {"met": "MET", "not_met": "NOT MET", "unknown": "UNKNOWN"}[self.status.value]
        kind = self.criterion.kind.capitalize()
        return f"[{tag}] {kind}: \"{self.criterion.text}\" - {self.reason}"


def _cmp(op: str, x: float, a: float, b: Optional[float]) -> bool:
    if op == "between":
        return a <= x <= b
    if op == ">=":
        return x >= a
    if op == "<=":
        return x <= a
    if op == ">":
        return x > a
    if op == "<":
        return x < a
    raise ValueError(f"unsupported numeric op {op}")


def _code_match(codes, patient_codes) -> bool:
    for c in codes:
        c = c.upper()
        for pc in patient_codes:
            pc = pc.upper()
            if pc == c or pc.startswith(c + ".") or (len(c) == 3 and pc.startswith(c)):
                return True
    return False


def evaluate_rule(rule: Rule, patient: dict) -> RuleResult:
    t = rule.type
    if t in ("age", "ecog"):
        v = patient.get(rule.field)
        if v is None:
            return RuleResult(rule, Tri.UNKNOWN, None, rule.field)
        return RuleResult(rule, Tri.from_bool(_cmp(rule.op, float(v), rule.value, rule.value2)), v)
    if t == "lab":
        labs = patient.get("labs") or {}
        v = labs.get(rule.field)
        if v is None:
            return RuleResult(rule, Tri.UNKNOWN, None, rule.field)
        return RuleResult(rule, Tri.from_bool(_cmp(rule.op, float(v), rule.value, rule.value2)), v)
    if t == "sex":
        v = patient.get("sex")
        if v is None:
            return RuleResult(rule, Tri.UNKNOWN, None, "sex")
        return RuleResult(rule, Tri.from_bool(str(v).upper() in rule.values), v)
    if t == "diagnosis":
        dx = patient.get("diagnoses")
        if dx is None:
            return RuleResult(rule, Tri.UNKNOWN, None, "diagnoses")
        return RuleResult(rule, Tri.from_bool(_code_match(rule.values, dx)), list(dx))
    if t == "medication":
        meds = patient.get("medications")
        if meds is None:
            return RuleResult(rule, Tri.UNKNOWN, None, "medications")
        lower = {m.lower() for m in meds}
        hit = any(v.lower() in lower for v in rule.values)
        return RuleResult(rule, Tri.from_bool(hit), list(meds))
    if t == "pregnancy":
        sex = (patient.get("sex") or "").upper()
        preg = patient.get("pregnant")
        if sex == "M":
            preg = False
        if preg is None:
            return RuleResult(rule, Tri.UNKNOWN, None, "pregnant")
        return RuleResult(rule, Tri.from_bool(bool(preg) == bool(rule.value)), preg)
    raise ValueError(f"unknown rule type {t}")


def _fmt_obs(rr: RuleResult) -> str:
    r = rr.rule
    label = LAB_LABELS.get(r.field, r.field)
    if rr.missing_field:
        return f"{label} not recorded"
    if r.type in ("lab", "age", "ecog"):
        unit = f" {r.unit}" if r.unit else ""
        return f"{label} = {rr.observed:g}{unit}"
    if r.type == "diagnosis":
        return f"diagnoses = {', '.join(rr.observed) or 'none'}"
    if r.type == "medication":
        return f"medications = {', '.join(rr.observed) or 'none'}"
    return f"{label} = {rr.observed}"


def evaluate_criterion(criterion: Criterion, patient: dict) -> CriterionResult:
    if not criterion.parsed:
        return CriterionResult(
            criterion, Status.UNKNOWN, Tri.UNKNOWN, [],
            "could not be parsed into a structured rule; needs manual review",
        )
    rrs = [evaluate_rule(r, patient) for r in criterion.rules]
    truth = tri_all(rr.truth for rr in rrs)
    if criterion.kind == "inclusion":
        status = {Tri.TRUE: Status.MET, Tri.FALSE: Status.NOT_MET, Tri.UNKNOWN: Status.UNKNOWN}[truth]
    else:
        status = {Tri.TRUE: Status.NOT_MET, Tri.FALSE: Status.MET, Tri.UNKNOWN: Status.UNKNOWN}[truth]
    parts = [f"{_fmt_obs(rr)} (rule: {rr.rule.describe()} -> {rr.truth.value})" for rr in rrs]
    reason = "; ".join(parts)
    if criterion.kind == "exclusion":
        reason += {
            Tri.TRUE: " => exclusion applies",
            Tri.FALSE: " => exclusion does not apply",
            Tri.UNKNOWN: " => cannot rule out exclusion",
        }[truth]
    return CriterionResult(criterion, status, truth, rrs, reason)


def evaluate_trial(trial, patient: dict) -> list:
    return [evaluate_criterion(c, patient) for c in trial.criteria]
