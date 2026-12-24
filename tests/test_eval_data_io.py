import json

import pandas as pd
import pytest

from ctmatch.parser_eval import (DSLError, atoms_match, evaluate_parser, load_labeled, parse_gold_rule,
                                 report_markdown)
from ctmatch.models import Rule
from ctmatch.synth import build_trials, generate_patients, load_patients, load_trials, patients_to_frame, save_dataset


def test_dsl_parsing():
    assert parse_gold_rule("lab egfr between 20 60") == Rule("lab", "egfr", "between", 20.0, 60.0, unit="mL/min/1.73m2")
    assert parse_gold_rule("dx M05,M06").values == ("M05", "M06")
    assert parse_gold_rule("preg false").value is False


@pytest.mark.parametrize("bad", ["", "lab glucose > 5", "age between 1", "foo 1"])
def test_dsl_errors(bad):
    with pytest.raises(DSLError):
        parse_gold_rule(bad)


def test_load_labeled_rejects_missing_separator(tmp_path):
    f = tmp_path / "x.txt"
    f.write_text("no separator here\n")
    with pytest.raises(DSLError):
        load_labeled(f)


def test_medication_subset_matching():
    pred = Rule("medication", "medication", "any_of", values=("warfarin", "apixaban", "rivaroxaban"))
    assert atoms_match(pred, Rule("medication", "medication", "any_of", values=("warfarin",)))
    assert not atoms_match(pred, Rule("medication", "medication", "any_of", values=("heparin",)))


def test_between_requires_upper_match():
    a = Rule("age", "age", "between", 18, 75)
    assert atoms_match(a, Rule("age", "age", "between", 18, 75))
    assert not atoms_match(a, Rule("age", "age", "between", 18, 70))


class Perfect:
    def __init__(self, items):
        self.m = {it["text"]: it["gold"] for it in items}

    def parse_text(self, t):
        return list(self.m[t])


def test_metrics_perfect_and_empty_parser(root):
    items = load_labeled(root / "data" / "labeled_criteria_dev.txt")
    assert evaluate_parser(items, Perfect(items))["micro"]["f1"] == 1.0

    class Empty:
        def parse_text(self, t):
            return []

    r = evaluate_parser(items, Empty())
    assert r["micro"]["recall"] == 0.0 and r["abstention_accuracy"] == 1.0


def test_metric_counts_fp_fn():
    items = [{"text": "a", "gold": [Rule("age", "age", ">=", 18)]}]

    class Wrong:
        def parse_text(self, t):
            return [Rule("age", "age", ">", 18)]

    r = evaluate_parser(items, Wrong())
    assert r["per_type"]["age"] == {**r["per_type"]["age"], "tp": 0, "fp": 1, "fn": 1}
    assert r["exact_criterion_accuracy"] == 0.0


def test_labeled_sets_sizes_and_rule_parser_scores(root):
    dev = load_labeled(root / "data" / "labeled_criteria_dev.txt")
    test = load_labeled(root / "data" / "labeled_criteria_test.txt")
    assert len(dev) == 72 and len(test) == 52
    r = evaluate_parser(test)
    assert r["micro"]["precision"] == 1.0 and r["micro"]["recall"] >= 0.95
    assert "| age |" in report_markdown(r, "t")


def test_patients_deterministic_and_synthetic():
    a, b = generate_patients(50, seed=7), generate_patients(50, seed=7)
    assert a == b and all(p["synthetic"] for p in a)
    assert generate_patients(50, seed=8) != a


def test_patient_value_ranges():
    ps = generate_patients(300, seed=1)
    assert all(18 <= p["age"] <= 92 for p in ps)
    assert all(p["pregnant"] is False for p in ps if p["sex"] == "M")
    assert not any("C61" in (p["diagnoses"] or []) for p in ps if p["sex"] == "F")
    missing = sum(p["labs"]["ntprobnp"] is None for p in ps) / len(ps)
    assert 0.2 < missing < 0.8


def test_trials_are_fictional():
    for t in build_trials():
        assert "fictional" in t.sponsor.lower() and "fictional" in t.site.lower()
        assert t.trial_id.startswith("MVR-")


def test_save_and_load_dataset(tmp_path):
    info = save_dataset(tmp_path, n=20, seed=3)
    assert info == {"trials": 12, "patients": 20, "seed": 3}
    assert len(load_trials(tmp_path / "trials.json")) == 12
    assert len(load_patients(tmp_path / "patients.json")) == 20
    assert len(pd.read_csv(tmp_path / "patients.csv")) == 20


def test_shipped_data_matches_generator(root):
    shipped = json.loads((root / "data" / "patients.json").read_text())
    assert shipped == generate_patients(400, seed=42)


def test_frame_flags_missing_lists():
    ps = generate_patients(200, seed=42)
    df = patients_to_frame(ps)
    assert (~df["diagnoses_recorded"]).sum() == sum(p["diagnoses"] is None for p in ps)
    assert "lab_hba1c" in df.columns
