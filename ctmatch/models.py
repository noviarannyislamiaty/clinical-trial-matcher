"""Core data structures: rules, criteria, trials, and three-valued logic."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

CRITERION_TYPES = ("age", "sex", "lab", "diagnosis", "medication", "ecog", "pregnancy")
NUMERIC_OPS = ("between", ">=", "<=", ">", "<")
SET_OPS = ("any_of",)
EQ_OPS = ("==",)
ALL_OPS = NUMERIC_OPS + SET_OPS + EQ_OPS + ("in",)

# Canonical lab fields and their units.
LAB_UNITS = {
    "hba1c": "%",
    "egfr": "mL/min/1.73m2",
    "alt": "U/L",
    "hemoglobin": "g/dL",
    "platelets": "x10^9/L",
    "creatinine": "mg/dL",
    "ldl": "mg/dL",
    "sbp": "mmHg",
    "bmi": "kg/m2",
    "potassium": "mmol/L",
    "ntprobnp": "pg/mL",
}

LAB_LABELS = {
    "hba1c": "HbA1c",
    "egfr": "eGFR",
    "alt": "ALT",
    "hemoglobin": "Hemoglobin",
    "platelets": "Platelets",
    "creatinine": "Creatinine",
    "ldl": "LDL-C",
    "sbp": "Systolic BP",
    "bmi": "BMI",
    "potassium": "Potassium",
    "ntprobnp": "NT-proBNP",
}


class Tri(str, Enum):
    """Kleene three-valued truth value."""

    TRUE = "true"
    FALSE = "false"
    UNKNOWN = "unknown"

    @staticmethod
    def from_bool(b: bool) -> "Tri":
        return Tri.TRUE if b else Tri.FALSE

    def __and__(self, other: "Tri") -> "Tri":  # type: ignore[override]
        if self is Tri.FALSE or other is Tri.FALSE:
            return Tri.FALSE
        if self is Tri.UNKNOWN or other is Tri.UNKNOWN:
            return Tri.UNKNOWN
        return Tri.TRUE

    def __or__(self, other: "Tri") -> "Tri":  # type: ignore[override]
        if self is Tri.TRUE or other is Tri.TRUE:
            return Tri.TRUE
        if self is Tri.UNKNOWN or other is Tri.UNKNOWN:
            return Tri.UNKNOWN
        return Tri.FALSE

    def __invert__(self) -> "Tri":
        if self is Tri.TRUE:
            return Tri.FALSE
        if self is Tri.FALSE:
            return Tri.TRUE
        return Tri.UNKNOWN


def tri_all(values) -> Tri:
    out = Tri.TRUE
    for v in values:
        out = out & v
    return out


class Status(str, Enum):
    """Criterion-level outcome for a patient."""

    MET = "met"
    NOT_MET = "not_met"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Rule:
    """One atomic, machine-checkable condition."""

    type: str
    field: str
    op: str
    value: Any = None
    value2: Optional[float] = None
    values: tuple = ()
    unit: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "type": self.type,
            "field": self.field,
            "op": self.op,
            "value": self.value,
            "value2": self.value2,
            "values": list(self.values),
            "unit": self.unit,
        }

    @staticmethod
    def from_dict(d: dict) -> "Rule":
        return Rule(
            type=d["type"],
            field=d["field"],
            op=d["op"],
            value=d.get("value"),
            value2=d.get("value2"),
            values=tuple(d.get("values") or ()),
            unit=d.get("unit"),
        )

    def key(self) -> tuple:
        """Comparison key used by the parser evaluation (exact match)."""

        def norm(x):
            if isinstance(x, bool) or x is None or isinstance(x, str):
                return x
            return round(float(x), 3)

        return (
            self.type,
            self.field,
            self.op,
            norm(self.value),
            norm(self.value2),
            tuple(sorted(str(v).upper() for v in self.values)),
        )

    def describe(self) -> str:
        label = LAB_LABELS.get(self.field, self.field)
        unit = f" {self.unit}" if self.unit else ""
        if self.op == "between":
            return f"{self.value:g} <= {label} <= {self.value2:g}{unit}"
        if self.op in (">=", "<=", ">", "<"):
            return f"{label} {self.op} {self.value:g}{unit}"
        if self.op == "any_of":
            return f"{label} any of [{', '.join(self.values)}]"
        if self.op == "in":
            return f"{label} in [{', '.join(self.values)}]"
        if self.op == "==":
            return f"{label} == {self.value}"
        return f"{label} {self.op} {self.value}"


@dataclass
class Criterion:
    id: str
    kind: str  # "inclusion" | "exclusion"
    text: str
    rules: list = field(default_factory=list)
    parser: str = "rule"

    @property
    def parsed(self) -> bool:
        return len(self.rules) > 0

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "text": self.text,
            "parsed": self.parsed,
            "parser": self.parser,
            "rules": [r.to_dict() for r in self.rules],
        }


@dataclass
class Trial:
    trial_id: str
    title: str
    phase: str
    condition: str
    sponsor: str
    site: str
    inclusion: list
    exclusion: list
    criteria: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "trial_id": self.trial_id,
            "title": self.title,
            "phase": self.phase,
            "condition": self.condition,
            "sponsor": self.sponsor,
            "site": self.site,
            "inclusion": list(self.inclusion),
            "exclusion": list(self.exclusion),
        }
