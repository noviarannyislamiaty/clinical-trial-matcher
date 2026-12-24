"""Evaluate the criteria parser against a hand-labeled set.

Atom-level matching per criterion type:
* age / ecog / lab: same field, operator and thresholds (tolerance 1e-6)
* sex, pregnancy: same value
* diagnosis: identical set of ICD-10 code prefixes
* medication: every gold drug is covered by the predicted drug list
"""
from __future__ import annotations

import json
from pathlib import Path

from .models import CRITERION_TYPES, LAB_UNITS, Rule
from .parser import RuleParser


class DSLError(ValueError):
    pass


def parse_gold_rule(s: str) -> Rule:
    tok = s.split()
    if not tok:
        raise DSLError("empty rule")
    kind = tok[0]
    try:
        if kind in ("age", "ecog"):
            op, a = tok[1], float(tok[2])
            b = float(tok[3]) if op == "between" else None
            return Rule(kind, kind, op, a, b, unit="years" if kind == "age" else None)
        if kind == "lab":
            field, op, a = tok[1], tok[2], float(tok[3])
            if field not in LAB_UNITS:
                raise DSLError(f"unknown lab {field}")
            b = float(tok[4]) if op == "between" else None
            return Rule("lab", field, op, a, b, unit=LAB_UNITS[field])
        if kind == "sex":
            return Rule("sex", "sex", "in", values=(tok[1].upper(),))
        if kind == "dx":
            return Rule("diagnosis", "diagnosis", "any_of", values=tuple(c.strip().upper() for c in " ".join(tok[1:]).split(",")))
        if kind == "med":
            return Rule("medication", "medication", "any_of", values=tuple(c.strip().lower() for c in " ".join(tok[1:]).split(",")))
        if kind == "preg":
            return Rule("pregnancy", "pregnant", "==", tok[1].lower() == "true")
    except (IndexError, ValueError) as e:
        raise DSLError(f"bad rule {s!r}: {e}") from e
    raise DSLError(f"unknown rule kind {kind!r}")


def load_labeled(path: str | Path) -> list:
    items = []
    for ln, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "||" not in line:
            raise DSLError(f"line {ln}: missing '||'")
        text, gold = (x.strip() for x in line.split("||", 1))
        rules = [] if gold.lower() == "none" else [parse_gold_rule(g.strip()) for g in gold.split(";")]
        items.append({"text": text, "gold": rules})
    return items


def atoms_match(pred: Rule, gold: Rule) -> bool:
    if pred.type != gold.type or pred.field != gold.field:
        return False
    if gold.type == "medication":
        return set(gold.values) <= {v.lower() for v in pred.values}
    if gold.type in ("diagnosis", "sex"):
        return {v.upper() for v in pred.values} == {v.upper() for v in gold.values}
    if gold.type == "pregnancy":
        return pred.value == gold.value
    if pred.op != gold.op:
        return False
    if abs(float(pred.value) - float(gold.value)) > 1e-6:
        return False
    if gold.op == "between":
        return pred.value2 is not None and abs(float(pred.value2) - float(gold.value2)) <= 1e-6
    return True


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = 2 * p * r / (p + r) if p and r else (0.0 if (p is not None and r is not None) else None)
    return p, r, f


def evaluate_parser(items: list, parser=None) -> dict:
    parser = parser or RuleParser()
    counts = {t: {"tp": 0, "fp": 0, "fn": 0} for t in CRITERION_TYPES}
    errors = []
    none_total = none_correct = exact = 0
    for it in items:
        pred = parser.parse_text(it["text"])
        gold = list(it["gold"])
        unmatched_gold = list(gold)
        item_ok = True
        for p in pred:
            hit = next((g for g in unmatched_gold if atoms_match(p, g)), None)
            if hit is not None:
                unmatched_gold.remove(hit)
                counts[p.type]["tp"] += 1
            else:
                counts[p.type]["fp"] += 1
                item_ok = False
                errors.append({"text": it["text"], "error": "false_positive", "rule": p.describe()})
        for g in unmatched_gold:
            counts[g.type]["fn"] += 1
            item_ok = False
            errors.append({"text": it["text"], "error": "missed", "rule": g.describe()})
        if not gold:
            none_total += 1
            none_correct += int(not pred)
        exact += int(item_ok)
    per_type = {}
    for t, c in counts.items():
        p, r, f = _prf(c["tp"], c["fp"], c["fn"])
        per_type[t] = {**c, "support": c["tp"] + c["fn"], "precision": p, "recall": r, "f1": f}
    tp = sum(c["tp"] for c in counts.values())
    fp = sum(c["fp"] for c in counts.values())
    fn = sum(c["fn"] for c in counts.values())
    p, r, f = _prf(tp, fp, fn)
    return {
        "n_criteria": len(items),
        "n_gold_atoms": tp + fn,
        "per_type": per_type,
        "micro": {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f},
        "exact_criterion_accuracy": exact / len(items) if items else None,
        "abstention_accuracy": none_correct / none_total if none_total else None,
        "n_abstention_items": none_total,
        "errors": errors,
    }


def _fmt(x):
    return "-" if x is None else f"{x:.3f}"


def report_markdown(results: dict, title: str) -> str:
    lines = [f"### {title}", "",
             f"Criteria: {results['n_criteria']} | gold atoms: {results['n_gold_atoms']} | "
             f"exact-criterion accuracy: {_fmt(results['exact_criterion_accuracy'])} | "
             f"abstention accuracy (no-rule items): {_fmt(results['abstention_accuracy'])} "
             f"(n={results['n_abstention_items']})", "",
             "| Type | Support | TP | FP | FN | Precision | Recall | F1 |",
             "|---|---|---|---|---|---|---|---|"]
    for t, m in results["per_type"].items():
        lines.append(f"| {t} | {m['support']} | {m['tp']} | {m['fp']} | {m['fn']} | {_fmt(m['precision'])} | {_fmt(m['recall'])} | {_fmt(m['f1'])} |")
    mi = results["micro"]
    lines.append(f"| **micro** | {mi['tp'] + mi['fn']} | {mi['tp']} | {mi['fp']} | {mi['fn']} | {_fmt(mi['precision'])} | {_fmt(mi['recall'])} | {_fmt(mi['f1'])} |")
    if results["errors"]:
        lines += ["", "Errors:", ""]
        lines += [f"- {e['error']}: `{e['rule']}` in \"{e['text']}\"" for e in results["errors"]]
    return "\n".join(lines) + "\n"


def save_results(results: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(results, indent=2), encoding="utf-8")
