import csv
import io

from ctmatch.models import Criterion, Rule, Trial
from ctmatch.ranking import (FUNNEL_STAGES, REVIEW_COLUMNS, funnel_counts, match_all, match_patient_trial,
                             rank_trials, review_queue_csv, review_queue_rows)


def mk_trial(tid, crits):
    t = Trial(tid, f"Trial {tid}", "Phase 2", "x", "Fictional", "Fictional", [], [])
    t.criteria = crits
    return t


def C(cid, kind, *rules, text="c"):
    return Criterion(cid, kind, text, list(rules))


AGE = Rule("age", "age", "between", 18, 75)
HBA = Rule("lab", "hba1c", ">=", 7)
NTP = Rule("lab", "ntprobnp", ">=", 600)
INS = Rule("medication", "medication", "any_of", values=("insulin",))
MALE = Rule("sex", "sex", "in", values=("M",))


def test_potential_match(patient):
    m = match_patient_trial(patient, mk_trial("A", [C("1", "inclusion", AGE), C("2", "exclusion", INS)]))
    assert m.category == "potential_match" and m.score == 1.0


def test_needs_data(patient):
    m = match_patient_trial(patient, mk_trial("B", [C("1", "inclusion", AGE), C("2", "inclusion", NTP)]))
    assert m.category == "needs_data" and m.missing_fields == ["ntprobnp"] and m.score == 0.75


def test_excluded_score_capped(patient):
    m = match_patient_trial(patient, mk_trial("C", [C(str(i), "inclusion", AGE) for i in range(9)] + [C("x", "inclusion", MALE)]))
    assert m.category == "excluded" and m.score <= 0.49


def test_unparsed_does_not_block_potential_match(patient):
    m = match_patient_trial(patient, mk_trial("D", [C("1", "inclusion", AGE), C("2", "inclusion", text="consent")]))
    assert m.category == "potential_match" and len(m.manual_checks) == 1


def test_ranking_order(patient):
    trials = [
        mk_trial("EXC", [C("1", "inclusion", MALE)]),
        mk_trial("NEED", [C("1", "inclusion", NTP)]),
        mk_trial("OK", [C("1", "inclusion", AGE, HBA)]),
    ]
    assert [m.trial_id for m in rank_trials(patient, trials)] == ["OK", "NEED", "EXC"]
    assert len(rank_trials(patient, trials, top_k=2)) == 2


def test_explanations_failures_first(patient):
    m = match_patient_trial(patient, mk_trial("E", [C("1", "inclusion", AGE), C("2", "inclusion", MALE)]))
    exps = m.explanations()
    assert exps[0].startswith("[NOT MET]") and exps[-1].startswith("[MET]")


def test_to_dict_fields(patient):
    d = match_patient_trial(patient, mk_trial("A", [C("1", "inclusion", AGE)])).to_dict()
    assert {"category", "score", "explanations", "missing_fields", "manual_checks"} <= set(d)


def test_funnel_monotone_and_stages(patient):
    trials = [mk_trial("A", [C("1", "inclusion", AGE)]), mk_trial("B", [C("1", "inclusion", MALE)]),
              mk_trial("C", [C("1", "inclusion", HBA), C("2", "exclusion", Rule("medication", "medication", "any_of", values=("metformin",)))]),
              mk_trial("D", [C("1", "inclusion", NTP)])]
    f = funnel_counts(match_all([patient], trials))
    assert list(f) == FUNNEL_STAGES
    vals = list(f.values())
    assert vals == sorted(vals, reverse=True)
    assert vals == [4, 3, 3, 2, 1]


def test_review_queue_excludes_ineligible(patient):
    trials = [mk_trial("A", [C("1", "inclusion", AGE)]), mk_trial("B", [C("1", "inclusion", MALE)]),
              mk_trial("D", [C("1", "inclusion", NTP)])]
    rows = review_queue_rows(match_all([patient], trials))
    assert [r["trial_id"] for r in rows] == ["A", "D"]
    assert rows[0]["priority"] == "high" and rows[1]["priority"] == "medium"
    assert "ntprobnp" in rows[1]["next_action"]


def test_review_queue_csv_header(patient):
    text = review_queue_csv(match_all([patient], [mk_trial("A", [C("1", "inclusion", AGE)])]))
    rows = list(csv.DictReader(io.StringIO(text)))
    assert list(rows[0]) == REVIEW_COLUMNS and rows[0]["reviewer_decision"] == ""


def test_low_priority_when_many_unknowns(patient):
    t = mk_trial("L", [C("1", "inclusion", NTP), C("2", "inclusion", Rule("ecog", "ecog", "<=", 1))])
    assert review_queue_rows(match_all([patient], [t]))[0]["priority"] == "low"


def test_real_catalogue_patient(trials):
    p = {"patient_id": "X", "age": 60, "sex": "M", "diagnoses": ["E11.9"], "medications": ["metformin"],
         "labs": {"hba1c": 8.0, "egfr": 80, "alt": 25}, "ecog": None, "pregnant": None}
    top = rank_trials(p, trials, top_k=1)[0]
    assert top.trial_id == "MVR-T2D-101" and top.category == "potential_match"
