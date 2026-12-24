"""Command line interface: python -m ctmatch <command>."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import DISCLAIMER
from .parser import RuleParser
from .parser_eval import evaluate_parser, load_labeled, report_markdown
from .pipeline import DATA, ROOT, load_parsed_trials, run_all
from .ranking import rank_trials
from .synth import load_patients, save_dataset


def _parser(args):
    if getattr(args, "llm", "none") == "offline":
        from .llm_adapter import HybridParser, OfflineLLMExtractor

        return HybridParser(OfflineLLMExtractor())
    if getattr(args, "llm", "none") == "anthropic":
        from .llm_adapter import AnthropicExtractor, HybridParser

        return HybridParser(AnthropicExtractor())
    return RuleParser()


def cmd_generate(args) -> int:
    print(json.dumps(save_dataset(args.data_dir, n=args.n, seed=args.seed)))
    return 0


def cmd_parse(args) -> int:
    rules = _parser(args).parse_text(args.text)
    print(json.dumps({"text": args.text, "rules": [r.to_dict() for r in rules],
                      "parsed": bool(rules)}, indent=2, ensure_ascii=False))
    return 0


def cmd_match(args) -> int:
    data_dir = Path(args.data_dir)
    trials = load_parsed_trials(data_dir, _parser(args))
    patients = {p["patient_id"]: p for p in load_patients(data_dir / "patients.json")}
    if args.patient not in patients:
        print(f"unknown patient {args.patient}", file=sys.stderr)
        return 2
    ranked = rank_trials(patients[args.patient], trials, top_k=args.top_k)
    print(f"DISCLAIMER: {DISCLAIMER}\n")
    for i, m in enumerate(ranked, 1):
        print(f"{i}. {m.trial_id} [{m.category}] score={m.score:.2f}  {m.trial_title}")
        if args.explain:
            for line in m.explanations():
                print("     " + line)
    return 0


def cmd_eval(args) -> int:
    res = evaluate_parser(load_labeled(args.labeled), _parser(args))
    print(report_markdown(res, f"Parser evaluation: {Path(args.labeled).name}"))
    return 0


def cmd_run_all(args) -> int:
    summary = run_all(Path(args.data_dir), Path(args.out_dir), Path(args.docs_dir))
    print(json.dumps({k: summary[k] for k in ("n_trials", "n_patients", "n_pairs", "categories", "funnel")}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="ctmatch", description="Clinical trial pre-screening (synthetic demo). " + DISCLAIMER)
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate-data", help="regenerate synthetic trials/patients")
    g.add_argument("--data-dir", default=str(DATA))
    g.add_argument("--n", type=int, default=400)
    g.add_argument("--seed", type=int, default=42)
    g.set_defaults(func=cmd_generate)

    for name, fn, hlp in (("parse", cmd_parse, "parse one criterion"),):
        p = sub.add_parser(name, help=hlp)
        p.add_argument("text")
        p.add_argument("--llm", choices=["none", "offline", "anthropic"], default="none")
        p.set_defaults(func=fn)

    m = sub.add_parser("match", help="rank trials for one patient")
    m.add_argument("--patient", required=True)
    m.add_argument("--top-k", type=int, default=3)
    m.add_argument("--explain", action="store_true")
    m.add_argument("--data-dir", default=str(DATA))
    m.add_argument("--llm", choices=["none", "offline", "anthropic"], default="none")
    m.set_defaults(func=cmd_match)

    e = sub.add_parser("evaluate-parser", help="precision/recall on a labeled criteria file")
    e.add_argument("--labeled", default=str(DATA / "labeled_criteria_test.txt"))
    e.add_argument("--llm", choices=["none", "offline", "anthropic"], default="none")
    e.set_defaults(func=cmd_eval)

    r = sub.add_parser("run-all", help="full demo: matches, review queue, funnel PNG, parser eval")
    r.add_argument("--data-dir", default=str(DATA))
    r.add_argument("--out-dir", default=str(ROOT / "outputs"))
    r.add_argument("--docs-dir", default=str(ROOT / "docs"))
    r.set_defaults(func=cmd_run_all)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
