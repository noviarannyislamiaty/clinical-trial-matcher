"""End-to-end demo pipeline used by the CLI (``run-all``)."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd

from . import DISCLAIMER
from .charts import funnel_chart, parser_metrics_chart
from .parser import RuleParser, parse_trial
from .parser_eval import evaluate_parser, load_labeled, report_markdown, save_results
from .ranking import funnel_counts, match_all, rank_trials, review_queue_csv, review_queue_rows
from .synth import load_patients, load_trials

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def load_parsed_trials(data_dir: Path = DATA, parser=None) -> list:
    trials = load_trials(data_dir / "trials.json")
    p = parser or RuleParser()
    return [parse_trial(t, p) for t in trials]


def run_all(data_dir: Path = DATA, out_dir: Path = ROOT / "outputs", docs_dir: Path = ROOT / "docs") -> dict:
    data_dir, out_dir, docs_dir = Path(data_dir), Path(out_dir), Path(docs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)
    trials = load_parsed_trials(data_dir)
    patients = load_patients(data_dir / "patients.json")

    # parsed rules of the trial catalogue
    parsed = {t.trial_id: [c.to_dict() for c in t.criteria] for t in trials}
    (out_dir / "parsed_trials.json").write_text(json.dumps(parsed, indent=2, ensure_ascii=False), encoding="utf-8")
    n_crit = sum(len(t.criteria) for t in trials)
    n_parsed = sum(c.parsed for t in trials for c in t.criteria)

    matches = match_all(patients, trials)
    pd.DataFrame([m.to_dict(with_explanations=False) for m in matches]).to_csv(out_dir / "all_matches.csv", index=False)
    (out_dir / "review_queue.csv").write_text(review_queue_csv(matches), encoding="utf-8")

    # top-3 per patient with explanations
    top = {p["patient_id"]: [m.to_dict() for m in rank_trials(p, trials, top_k=3)] for p in patients}
    (out_dir / "top3_per_patient.json").write_text(json.dumps(top, indent=2, ensure_ascii=False), encoding="utf-8")

    funnel = funnel_counts(matches)
    funnel_chart(funnel, docs_dir / "match_funnel.png")

    cats = Counter(m.category for m in matches)
    per_trial = {}
    for t in trials:
        ms = [m for m in matches if m.trial_id == t.trial_id]
        per_trial[t.trial_id] = dict(Counter(m.category for m in ms))
    patients_with_pm = len({m.patient_id for m in matches if m.category == "potential_match"})
    queue = review_queue_rows(matches)

    evals = {}
    for split in ("dev", "test"):
        res = evaluate_parser(load_labeled(data_dir / f"labeled_criteria_{split}.txt"))
        save_results(res, out_dir / f"parser_eval_{split}.json")
        evals[split] = res
    (out_dir / "parser_eval.md").write_text(
        report_markdown(evals["dev"], "Dev split (used during parser development)")
        + "\n" + report_markdown(evals["test"], "Test split (held out, written before evaluation)"),
        encoding="utf-8",
    )
    parser_metrics_chart(evals["test"], docs_dir / "parser_metrics_test.png")

    summary = {
        "disclaimer": DISCLAIMER,
        "n_trials": len(trials),
        "n_patients": len(patients),
        "n_criteria": n_crit,
        "n_criteria_parsed": n_parsed,
        "n_pairs": len(matches),
        "categories": dict(cats),
        "patients_with_potential_match": patients_with_pm,
        "funnel": funnel,
        "review_queue_rows": len(queue),
        "review_queue_priority": dict(Counter(r["priority"] for r in queue)),
        "per_trial": per_trial,
        "parser_eval": {s: {"micro": e["micro"], "exact_criterion_accuracy": e["exact_criterion_accuracy"],
                            "abstention_accuracy": e["abstention_accuracy"]} for s, e in evals.items()},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
