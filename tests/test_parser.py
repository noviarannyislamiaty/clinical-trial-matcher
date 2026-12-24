import pytest

from ctmatch.models import Rule
from ctmatch.parser import RuleParser, parse_numeric_constraint, parse_trial
from ctmatch.synth import build_trials

P = RuleParser()


def one(text, typ):
    rs = [r for r in P.parse_text(text) if r.type == typ]
    assert len(rs) == 1, (text, rs)
    return rs[0]


@pytest.mark.parametrize("text,op,a,b", [
    ("Age 18 to 75 years", "between", 18, 75),
    ("Adults aged 40-80 years", "between", 40, 80),
    ("Aged between 18 and 65 years", "between", 18, 65),
    ("Age \u2265 50 years", ">=", 50, None),
    ("Age 18 years or older", ">=", 18, None),
    ("Patients at least 21 years of age", ">=", 21, None),
    ("Participants younger than 70 years", "<", 70, None),
    ("Age over 60 years", ">", 60, None),
    ("Age no more than 75 years", "<=", 75, None),
    ("Age 30\u201379 years", "between", 30, 79),
])
def test_age(text, op, a, b):
    r = one(text, "age")
    assert (r.op, r.value, r.value2) == (op, a, b)


def test_age_rejects_implausible_range():
    assert [r for r in P.parse_text("Age 18 to 750 years") if r.type == "age"] == []


@pytest.mark.parametrize("text,values", [
    ("Female participants only", ("F",)),
    ("Male patients", ("M",)),
    ("Postmenopausal women aged 55 to 85 years", ("F",)),
    ("Men aged 45 years or older", ("M",)),
])
def test_sex(text, values):
    assert one(text, "sex").values == values


@pytest.mark.parametrize("text", [
    "Men and women of any ethnicity", "Either sex, aged 18-70 years",
    "Pregnant or breastfeeding women", "Women of childbearing potential must use contraception",
])
def test_sex_not_restricted(text):
    assert [r for r in P.parse_text(text) if r.type == "sex"] == []


@pytest.mark.parametrize("text,field,op,a,b", [
    ("HbA1c between 7.0% and 10.5% at screening", "hba1c", "between", 7.0, 10.5),
    ("Hemoglobin A1c of at least 8%", "hba1c", ">=", 8, None),
    ("Glycated hemoglobin no lower than 7%", "hba1c", ">=", 7, None),
    ("eGFR \u2265 45 mL/min/1.73m\u00b2", "egfr", ">=", 45, None),
    ("Estimated glomerular filtration rate below 25", "egfr", "<", 25, None),
    ("ALT > 120 U/L", "alt", ">", 120, None),
    ("Hemoglobin < 10 g/dL", "hemoglobin", "<", 10, None),
    ("Platelet count \u2265 100,000/\u00b5L", "platelets", ">=", 100, None),
    ("Platelets below 75,000/mm3", "platelets", "<", 75, None),
    ("Serum potassium > 5.5 mmol/L", "potassium", ">", 5.5, None),
    ("NT-proBNP \u2265 600 pg/mL", "ntprobnp", ">=", 600, None),
    ("LDL cholesterol \u2265 130 mg/dL", "ldl", ">=", 130, None),
    ("Seated systolic blood pressure between 140 and 179 mmHg", "sbp", "between", 140, 179),
    ("Body mass index of 27 or higher", "bmi", ">=", 27, None),
    ("Serum creatinine > 2.0 mg/dL", "creatinine", ">", 2.0, None),
    ("BMI 30\u201340 kg/m\u00b2", "bmi", "between", 30, 40),
])
def test_labs(text, field, op, a, b):
    r = one(text, "lab")
    assert (r.field, r.op, r.value, r.value2) == (field, op, a, b)


def test_hemoglobin_g_per_l_converted():
    r = one("Hemoglobin less than 90 g/L", "lab")
    assert r.value == 9.0 and r.unit == "g/dL"


def test_hba1c_not_confused_with_hemoglobin():
    rs = P.parse_text("Hemoglobin A1c \u2265 7%")
    assert [r.field for r in rs if r.type == "lab"] == ["hba1c"]


def test_two_labs_in_one_criterion():
    rs = [r for r in P.parse_text("HbA1c \u2265 7.0% and eGFR \u2265 30 mL/min/1.73m\u00b2") if r.type == "lab"]
    assert {(r.field, r.value) for r in rs} == {("hba1c", 7.0), ("egfr", 30.0)}


def test_uln_threshold_routed_to_manual_review():
    assert P.parse_text("ALT greater than 3 x ULN") == []


def test_lab_without_threshold_ignored():
    assert [r for r in P.parse_text("ALT measured at screening") if r.type == "lab"] == []


@pytest.mark.parametrize("text,codes", [
    ("Diagnosis of type 2 diabetes mellitus (ICD-10 E11)", ("E11",)),
    ("Rheumatoid arthritis (M05 or M06)", ("M05", "M06")),
    ("Chronic hepatitis B (B18.1)", ("B18.1",)),
    ("History of stroke", ("I63",)),
    ("Diagnosis of NSCLC", ("C34",)),
    ("Persistent or permanent atrial fibrillation", ("I48",)),
    ("Established heart failure (ICD-10 I50.x)", ("I50",)),
])
def test_diagnosis(text, codes):
    assert one(text, "diagnosis").values == codes


@pytest.mark.parametrize("text,must", [
    ("Current use of insulin", {"insulin"}),
    ("Current anticoagulant therapy", {"warfarin", "apixaban"}),
    ("Currently taking an SGLT2 inhibitor", {"empagliflozin"}),
    ("Current use of a GLP-1 receptor agonist", {"semaglutide"}),
    ("Receiving an ACE inhibitor or angiotensin receptor blocker", {"lisinopril", "losartan"}),
    ("Prior exposure to adalimumab or etanercept", {"adalimumab", "etanercept"}),
])
def test_medication(text, must):
    assert must <= set(one(text, "medication").values)


@pytest.mark.parametrize("text,op,a,b", [
    ("ECOG performance status 0-1", "between", 0, 1),
    ("ECOG performance status \u2264 2", "<=", 2, None),
    ("ECOG PS 0 or 1", "between", 0, 1),
    ("ECOG performance status of 3 or higher", ">=", 3, None),
    ("ECOG score > 2", ">", 2, None),
])
def test_ecog(text, op, a, b):
    r = one(text, "ecog")
    assert (r.op, r.value, r.value2) == (op, a, b)


@pytest.mark.parametrize("text,val", [
    ("Pregnant or breastfeeding women", True),
    ("Lactating women", True),
    ("Breast-feeding", True),
    ("Women of childbearing potential must have a negative pregnancy test", False),
])
def test_pregnancy(text, val):
    assert one(text, "pregnancy").value is val


@pytest.mark.parametrize("text", [
    "Able to provide written informed consent",
    "Life expectancy of less than 12 weeks",
    "Brain metastases requiring active treatment",
    "Known hypersensitivity to the study drug or excipients",
])
def test_unparseable_returns_no_rules(text):
    assert P.parse_text(text) == []


def test_numeric_constraint_helper():
    assert parse_numeric_constraint(" between 1 and 2") == ("between", 1.0, 2.0)
    assert parse_numeric_constraint(" of at least 5") == (">=", 5.0, None)
    assert parse_numeric_constraint(" not recorded") is None


def test_parser_is_deterministic():
    t = "HbA1c between 7.0% and 10.5%, age 18-75 years, on metformin"
    assert P.parse_text(t) == P.parse_text(t)


def test_parse_trial_assigns_ids_and_kinds():
    t = parse_trial(build_trials()[0])
    assert t.criteria[0].id.endswith("-I1") and t.criteria[0].kind == "inclusion"
    assert any(c.kind == "exclusion" for c in t.criteria)
    assert len(t.criteria) == len(t.inclusion) + len(t.exclusion)


def test_catalogue_parse_coverage(trials):
    crit = [c for t in trials for c in t.criteria]
    unparsed = [c.text for c in crit if not c.parsed]
    assert len(crit) == 79
    assert len(unparsed) == 5  # the five intentionally free-form criteria


def test_rule_roundtrip():
    r = Rule("lab", "egfr", "between", 20.0, 60.0, unit="mL/min/1.73m2")
    assert Rule.from_dict(r.to_dict()) == r
