"""Rank trials per patient, build explanations, funnel and review queue."""
from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field

from .evaluator import evaluate_trial
from .models import Status

CATEGORY_ORDER = {"potential_match": 0, "needs_data": 1, "excluded": 2}
DEMOGRAPHIC_TYPES = {"age", "sex"}


@dataclass
class MatchResult:
    patient_id: str
    trial_id: str
    trial_title: str
    results: list = field(default_factory=list)

    @property
    def n_total(self) -> int:
        return len(self.results)

    @property
    def n_met(self) -> int:
        return sum(r.status is Status.MET for r in self.results)

    @property
    def n_not_met(self) -> int:
        return sum(r.status is Status.NOT_MET for r in self.results)

    @property
    def n_unknown(self) -> int:
        return sum(r.status is Status.UNKNOWN for r in self.results)

    @property
    def data_unknowns(self) -> list:
        return [r for r in self.results if r.status is Status.UNKNOWN and not r.unparsed]

    @property
    def manual_checks(self) -> list:
        return [r for r in self.results if r.unparsed]

    @property
    def missing_fields(self) -> list:
        out = []
        for r in self.data_unknowns:
            for f in r.missing_fields:
                if f not in out:
                    out.append(f)
        return out

    @property
    def category(self) -> str:
        if self.n_not_met:
            return "excluded"
        if self.data_unknowns:
            return "needs_data"
        return "potential_match"

    @property
    def score(self) -> float:
        """Share of criteria met; unknowns count half. Excluded pairs are capped at 0.49."""
        if not self.n_total:
            return 0.0
        s = (self.n_met + 0.5 * self.n_unknown) / self.n_total
        if self.category == "excluded":
            s = min(s, 0.49)
        return round(s, 4)

    def sort_key(self):
        return (CATEGORY_ORDER[self.category], -self.score, self.n_unknown, self.trial_id)

    def explanations(self) -> list:
        order = {Status.NOT_MET: 0, Status.UNKNOWN: 1, Status.MET: 2}
        return [r.explanation() for r in sorted(self.results, key=lambda r: order[r.status])]

    def to_dict(self, with_explanations: bool = True) -> dict:
        d = {
            "patient_id": self.patient_id,
            "trial_id": self.trial_id,
            "trial_title": self.trial_title,
            "category": self.category,
            "score": self.score,
            "n_criteria": self.n_total,
            "n_met": self.n_met,
            "n_not_met": self.n_not_met,
            "n_unknown": self.n_unknown,
            "missing_fields": self.missing_fields,
            "manual_checks": [r.criterion.text for r in self.manual_checks],
        }
        if with_explanations:
            d["explanations"] = self.explanations()
        return d


def match_patient_trial(patient: dict, trial) -> MatchResult:
    return MatchResult(patient["patient_id"], trial.trial_id, trial.title, evaluate_trial(trial, patient))


def rank_trials(patient: dict, trials: list, top_k: int | None = None) -> list:
    res = sorted((match_patient_trial(patient, t) for t in trials), key=lambda m: m.sort_key())
    return res[:top_k] if top_k else res


def match_all(patients: list, trials: list) -> list:
    out = []
    for p in patients:
        out.extend(rank_trials(p, trials))
    return out


FUNNEL_STAGES = [
    "Patient-trial pairs screened",
    "Pass demographics (age/sex)",
    "Pass clinical inclusion",
    "No exclusion triggered",
    "Complete data (potential match)",
]


def funnel_counts(matches: list) -> dict:
    """Sequential funnel; a pair drops out at the first stage it fails."""
    counts = [0] * 5
    for m in matches:
        counts[0] += 1
        demo_fail = any(
            r.status is Status.NOT_MET and r.criterion.kind == "inclusion"
            and any(rule.type in DEMOGRAPHIC_TYPES for rule in r.criterion.rules)
            for r in m.results
        )
        if demo_fail:
            continue
        counts[1] += 1
        if any(r.status is Status.NOT_MET and r.criterion.kind == "inclusion" for r in m.results):
            continue
        counts[2] += 1
        if any(r.status is Status.NOT_MET and r.criterion.kind == "exclusion" for r in m.results):
            continue
        counts[3] += 1
        if m.data_unknowns:
            continue
        counts[4] += 1
    return dict(zip(FUNNEL_STAGES, counts))


REVIEW_COLUMNS = [
    "priority", "patient_id", "trial_id", "trial_title", "category", "score",
    "n_met", "n_unknown", "missing_data", "manual_checks", "next_action",
    "reviewer_decision", "reviewer_notes",
]


def _priority(m: MatchResult) -> str:
    if m.category == "potential_match":
        return "high"
    if len(m.data_unknowns) <= 1:
        return "medium"
    return "low"


def _next_action(m: MatchResult) -> str:
    if m.category == "potential_match":
        return "Clinician chart review to confirm eligibility" + (
            " and verify manual-check criteria" if m.manual_checks else ""
        )
    return "Obtain missing data: " + ", ".join(m.missing_fields)


def review_queue_rows(matches: list) -> list:
    rows = []
    for m in matches:
        if m.category == "excluded":
            continue
        rows.append({
            "priority": _priority(m),
            "patient_id": m.patient_id,
            "trial_id": m.trial_id,
            "trial_title": m.trial_title,
            "category": m.category,
            "score": m.score,
            "n_met": m.n_met,
            "n_unknown": m.n_unknown,
            "missing_data": "; ".join(m.missing_fields),
            "manual_checks": " | ".join(r.criterion.text for r in m.manual_checks),
            "next_action": _next_action(m),
            "reviewer_decision": "",
            "reviewer_notes": "",
        })
    prio = {"high": 0, "medium": 1, "low": 2}
    rows.sort(key=lambda r: (prio[r["priority"]], -r["score"], r["patient_id"], r["trial_id"]))
    return rows


def review_queue_csv(matches: list) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=REVIEW_COLUMNS)
    w.writeheader()
    for r in review_queue_rows(matches):
        w.writerow(r)
    return buf.getvalue()
