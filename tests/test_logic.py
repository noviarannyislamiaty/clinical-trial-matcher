import pytest

from ctmatch.evaluator import evaluate_criterion, evaluate_rule
from ctmatch.models import Rule, Status, Tri, tri_all

T, F, U = Tri.TRUE, Tri.FALSE, Tri.UNKNOWN


@pytest.mark.parametrize("a,b,exp", [
    (T, T, T), (T, F, F), (T, U, U), (F, U, F), (U, U, U), (F, F, F),
])
def test_kleene_and(a, b, exp):
    assert (a & b) is exp and (b & a) is exp


@pytest.mark.parametrize("a,b,exp", [
    (T, T, T), (T, F, T), (T, U, T), (F, U, U), (U, U, U), (F, F, F),
])
def test_kleene_or(a, b, exp):
    assert (a | b) is exp


def test_not():
    assert ~T is F and ~F is T and ~U is U


def test_tri_all_empty_is_true():
    assert tri_all([]) is T


def test_age_rule(patient):
    assert evaluate_rule(Rule("age", "age", "between", 18, 75), patient).truth is T
    assert evaluate_rule(Rule("age", "age", "<", 50), patient).truth is F


def test_missing_age_unknown(patient):
    patient["age"] = None
    rr = evaluate_rule(Rule("age", "age", ">=", 18), patient)
    assert rr.truth is U and rr.missing_field == "age"


@pytest.mark.parametrize("op,a,b,exp", [
    ("between", 7.0, 10.5, T), (">=", 8.1, None, T), (">", 8.1, None, F),
    ("<=", 8.1, None, T), ("<", 8.0, None, F), ("between", 8.2, 9, F),
])
def test_lab_boundaries(patient, op, a, b, exp):
    assert evaluate_rule(Rule("lab", "hba1c", op, a, b), patient).truth is exp


def test_missing_lab_unknown(patient):
    rr = evaluate_rule(Rule("lab", "ntprobnp", ">=", 600), patient)
    assert rr.truth is U and rr.missing_field == "ntprobnp"


def test_lab_key_absent_unknown(patient):
    del patient["labs"]["alt"]
    assert evaluate_rule(Rule("lab", "alt", ">", 120), patient).truth is U


def test_diagnosis_prefix_match(patient):
    assert evaluate_rule(Rule("diagnosis", "diagnosis", "any_of", values=("E11",)), patient).truth is T
    assert evaluate_rule(Rule("diagnosis", "diagnosis", "any_of", values=("I50",)), patient).truth is F


def test_diagnosis_does_not_overmatch():
    p = {"diagnoses": ["E110"]}
    assert evaluate_rule(Rule("diagnosis", "diagnosis", "any_of", values=("E11.0",)), p).truth is F


def test_diagnosis_missing_list_unknown(patient):
    patient["diagnoses"] = None
    assert evaluate_rule(Rule("diagnosis", "diagnosis", "any_of", values=("E11",)), patient).truth is U


def test_medication_case_insensitive(patient):
    patient["medications"] = ["Metformin"]
    assert evaluate_rule(Rule("medication", "medication", "any_of", values=("metformin",)), patient).truth is T


def test_medication_missing_list_unknown(patient):
    patient["medications"] = None
    assert evaluate_rule(Rule("medication", "medication", "any_of", values=("insulin",)), patient).truth is U


def test_sex_rule(patient):
    assert evaluate_rule(Rule("sex", "sex", "in", values=("F",)), patient).truth is T
    assert evaluate_rule(Rule("sex", "sex", "in", values=("M",)), patient).truth is F


def test_pregnancy_male_is_false():
    p = {"sex": "M", "pregnant": None}
    assert evaluate_rule(Rule("pregnancy", "pregnant", "==", True), p).truth is F


def test_pregnancy_unknown_for_unrecorded_female():
    p = {"sex": "F", "pregnant": None}
    assert evaluate_rule(Rule("pregnancy", "pregnant", "==", True), p).truth is U


def test_ecog_missing_unknown(patient):
    assert evaluate_rule(Rule("ecog", "ecog", "<=", 1), patient).truth is U


def test_unknown_rule_type_raises(patient):
    with pytest.raises(ValueError):
        evaluate_rule(Rule("weird", "x", "==", 1), patient)


def test_inclusion_mapping(patient, make_crit):
    c = make_crit("inclusion", Rule("lab", "hba1c", ">=", 7))
    assert evaluate_criterion(c, patient).status is Status.MET
    c = make_crit("inclusion", Rule("lab", "hba1c", ">=", 9))
    assert evaluate_criterion(c, patient).status is Status.NOT_MET


def test_exclusion_mapping(patient, make_crit):
    c = make_crit("exclusion", Rule("medication", "medication", "any_of", values=("insulin",)))
    assert evaluate_criterion(c, patient).status is Status.MET
    c = make_crit("exclusion", Rule("medication", "medication", "any_of", values=("metformin",)))
    res = evaluate_criterion(c, patient)
    assert res.status is Status.NOT_MET and "exclusion applies" in res.reason


def test_exclusion_unknown_cannot_rule_out(patient, make_crit):
    c = make_crit("exclusion", Rule("lab", "ntprobnp", ">", 1000))
    res = evaluate_criterion(c, patient)
    assert res.status is Status.UNKNOWN and "cannot rule out" in res.reason


def test_and_within_criterion_false_dominates_unknown(patient, make_crit):
    c = make_crit("inclusion", Rule("lab", "ntprobnp", ">=", 1), Rule("age", "age", "<", 30))
    assert evaluate_criterion(c, patient).status is Status.NOT_MET


def test_unparsed_criterion_unknown(patient, make_crit):
    res = evaluate_criterion(make_crit("inclusion", text="Able to consent"), patient)
    assert res.status is Status.UNKNOWN and res.unparsed and "manual review" in res.reason


def test_explanation_cites_value(patient, make_crit):
    c = make_crit("inclusion", Rule("lab", "hba1c", "between", 7, 10.5, unit="%"), text="HbA1c 7-10.5%")
    exp = evaluate_criterion(c, patient).explanation()
    assert exp.startswith("[MET] Inclusion") and "8.1" in exp and "HbA1c 7-10.5%" in exp


def test_missing_fields_reported(patient, make_crit):
    patient["labs"]["egfr"] = None
    c = make_crit("inclusion", Rule("lab", "egfr", ">=", 45))
    assert evaluate_criterion(c, patient).missing_fields == ["egfr"]
