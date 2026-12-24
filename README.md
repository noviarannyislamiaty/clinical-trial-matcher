# Clinical Trial Pre-Screening Matcher

Patient-to-trial eligibility pre-screening: free-text inclusion/exclusion criteria are parsed into structured rules, synthetic patient records are checked against them with three-valued logic (met / not met / unknown), and each patient gets a ranked trial list with an explanation for every criterion. Possible matches go into a coordinator review queue (CSV).

> **Disclaimer.** This is a pre-screening aid for research coordinators. It is **not medical advice** and does **not** decide eligibility. Qualified clinicians and the study team make the final eligibility decision. Every trial, sponsor, site and patient here is **fictional or synthetic**. There is no real PHI.

## Client problem (fictional)

*Meridian Vale Research Hospital* (fictional) runs 12 sponsored studies for *Aurelith Therapeutics* (fictional). Its research coordinators screen patient charts against eligibility lists by hand. Most patient–trial pairs fail on a single obvious criterion, such as age, diagnosis or a lab threshold. The pairs that might work are often missing one value. The hospital wanted a tool that:

1. turns protocol criteria text into rules a computer can check, and shows which criteria it could **not** parse;
2. never treats missing data as a pass or a fail;
3. explains each decision criterion by criterion, so a coordinator can check it quickly;
4. produces a prioritised review queue with the next step for each pair (chart review, or which data to obtain).

## Solution

| Component | File | What it does |
|---|---|---|
| Rule parser (offline, deterministic) | `ctmatch/parser.py` | Regex and lexicon parser for **age, sex, labs** (HbA1c, eGFR, ALT, hemoglobin, platelets, creatinine, LDL-C, SBP, BMI, potassium, NT-proBNP; with unit normalisation), **ICD-10 diagnoses**, **medications** (generic names and drug classes), **ECOG**, **pregnancy**. When it is not sure, it returns no rule and sends the criterion to manual review (for example, thresholds given as "x ULN"). |
| LLM adapter (optional) | `ctmatch/llm_adapter.py` | Strict JSON schema plus a validator (types, fields, operators, plausible ranges, value normalisation). `OfflineLLMExtractor` is a deterministic stand-in. `AnthropicExtractor` uses the official SDK with structured outputs. `HybridParser` falls back to the rule parser on any invalid output or refusal. |
| 3-valued evaluator | `ctmatch/evaluator.py` | Kleene logic. Missing labs, ECOG, diagnosis list, medication list or pregnancy status give **unknown**. Inclusion and exclusion map to met / not met / unknown. |
| Ranking & explanations | `ctmatch/ranking.py` | Each pair is categorised as `potential_match`, `needs_data` or `excluded`. Score = (met + 0.5·unknown) / total. Explanations list failures first and cite the observed value and the rule. |
| Review queue | `ctmatch/ranking.py` | CSV with priority, missing data, manual-check criteria, next action and empty reviewer columns. |
| Parser evaluation | `ctmatch/parser_eval.py` | Precision, recall and F1 per criterion type on a hand-labeled criteria set (dev and test splits). |
| Charts | `ctmatch/charts.py` | Match funnel PNG and parser metrics PNG. |
| CLI / API | `ctmatch/cli.py`, `ctmatch/api.py` | `python -m ctmatch ...` and a FastAPI service. |
| Synthetic data | `ctmatch/synth.py`, `scripts/generate_data.py` | 12 hand-written fictional trials (79 criteria) and 400 seeded synthetic patients with realistic missingness. |

### Architecture

```
trials.json (free text) --> RuleParser / HybridParser(LLM + validation) --> Criterion[Rule...]
patients.json ----------------------------------------------+
                                                            v
                         evaluator (Kleene 3-valued logic) --> CriterionResult (met/not_met/unknown + reason)
                                                            v
                         ranking --> top-k per patient, funnel counts, review_queue.csv
                                                            v
                         CLI (run-all, match, parse, evaluate-parser) | FastAPI (/match, /parse, ...)
```

Evaluation semantics:
- The rules inside one criterion are combined with AND. An inclusion criterion that is TRUE is *met*. An exclusion criterion that is TRUE is *not met*, because the patient is excluded.
- FALSE dominates UNKNOWN (`FALSE AND UNKNOWN = FALSE`). A patient who clearly fails one rule is excluded even if other data is missing.
- Unparsed criteria do not block a `potential_match`. They appear as "manual checks" in the queue.
- Assumptions of this synthetic world: a recorded problem or medication list is treated as complete, and a missing list gives unknown. Pregnancy is FALSE for male patients.

## How to run

```bash
python3 -m pip install -r requirements.txt
python3 scripts/generate_data.py            # regenerate data/ (seed 42, 400 patients)
python3 -m ctmatch run-all                  # outputs/ + docs/*.png
python3 -m ctmatch match --patient SYN-0004 --top-k 3 --explain
python3 -m ctmatch parse "HbA1c between 7.0% and 10.5%"
python3 -m ctmatch evaluate-parser --labeled data/labeled_criteria_test.txt
python3 -m pytest -q
# API (needs: pip install uvicorn)
uvicorn ctmatch.api:app --reload            # GET /health /trials /trials/{id}/rules /patients/{id}/matches; POST /parse /match /validate-llm-output
```

Optional real LLM parsing (not needed for anything above):

```bash
pip install anthropic
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
python3 -m ctmatch parse "Glycated hemoglobin no lower than 7%" --llm anthropic
```

The adapter defaults to `claude-opus-5-6`, which requires 30-day data retention on the provider side. Under a zero-data-retention setup, pass `model="claude-opus-5-5"`. Do not send real patient data to any external API without the approvals your organisation requires. In this pipeline, only criteria text is sent to the LLM, never patient records.

## Measured demo results (from `python3 -m ctmatch run-all`, seed 42)

| Metric | Value |
|---|---|
| Trials / criteria | 12 trials, 79 criteria; **74 parsed** (93.7%), 5 sent to manual review (all 5 are the intentionally free-form criteria, e.g. "life expectancy", "planned transplant") |
| Patients / pairs screened | 400 synthetic patients, 4,800 patient–trial pairs |
| Pair categories | 244 `potential_match`, 156 `needs_data`, 4,400 `excluded` |
| Patients with at least one potential match | 189 / 400 (258 with at least one non-excluded trial) |
| Review queue | 400 rows: 244 high, 91 medium (one missing data item), 65 low |
| Most common missing data in queue | diagnosis list (55 rows), medication list (33), ECOG (21), BMI (18) |

Match funnel (sequential; a pair drops out at the first stage it fails):

| Stage | Pairs |
|---|---|
| Pairs screened | 4,800 (100%) |
| Pass demographics (age/sex) | 3,416 (71.2%) |
| Pass clinical inclusion | 467 (9.7%) |
| No exclusion triggered | 400 (8.3%) |
| Complete data (potential match) | 244 (5.1%) |

![Match funnel](docs/match_funnel.png)

### Parser evaluation (hand-labeled criteria)

There are two hand-labeled splits in `data/labeled_criteria_*.txt`, written in a small rule DSL:
- **dev**: 72 criteria, 71 gold atoms. These were available while the parser was developed. Result: micro P/R/F1 = 1.000 / 1.000 / 1.000.
- **test**: 52 criteria, 51 gold atoms. These were written before the first evaluation run, and the parser was not changed afterwards. Result: **micro precision 1.000, recall 0.980, F1 0.990**. Exact-criterion accuracy is 0.981, and abstention accuracy on the 6 "no rule" items (e.g. Karnofsky, CYP3A4 inhibitors, "x ULN") is 1.000. The one miss is the age written in words ("Age sixty-five or older").

| Type (test) | Support | Precision | Recall | F1 |
|---|---|---|---|---|
| age | 9 | 1.000 | 0.889 | 0.941 |
| sex | 2 | 1.000 | 1.000 | 1.000 |
| lab | 19 | 1.000 | 1.000 | 1.000 |
| diagnosis | 10 | 1.000 | 1.000 | 1.000 |
| medication | 5 | 1.000 | 1.000 | 1.000 |
| ecog | 3 | 1.000 | 1.000 | 1.000 |
| pregnancy | 3 | 1.000 | 1.000 | 1.000 |

![Parser metrics](docs/parser_metrics_test.png)

**Limits of these numbers.** The labeled sets are small, and the parser author also wrote them, so the phrasing is closer to the parser's lexicon than real protocols would be. Some per-type supports are tiny (sex n=2, ECOG n=3). Treat these numbers as a regression baseline, not as expected performance on real-world protocols. Medication atoms count as correct when every gold drug is covered by the predicted list. All other types need an exact match.

## Output files

- `outputs/review_queue.csv`: coordinator queue (priority, missing data, manual checks, next action, reviewer columns)
- `outputs/all_matches.csv`: all 4,800 pairs with category, score and counts
- `outputs/top3_per_patient.json`: top-3 trials per patient with criterion-level explanations
- `outputs/parsed_trials.json`: structured rules for every criterion
- `outputs/parser_eval.md`, `parser_eval_{dev,test}.json`: per-type metrics and error list
- `outputs/summary.json`: all headline numbers above
- `outputs/demo_match_SYN-0004.txt`: example CLI output with explanations
- `docs/match_funnel.png`, `docs/parser_metrics_test.png`

## Tests

`python3 -m pytest -q` runs **190 tests** covering: parser cases for every criterion type, unit conversion, abstention, Kleene truth tables, rule and criterion evaluation including missing data, inclusion/exclusion mapping, ranking order, funnel monotonicity, review queue content, LLM payload validation (good and bad payloads), the Anthropic adapter with a **fake client**, hybrid fallback, parser metrics maths, deterministic data generation, CLI commands, all API endpoints (FastAPI TestClient), PNG generation and run-to-run reproducibility.

**Not tested:** calls to the live Anthropic API (no key in this environment; the adapter is covered only with a fake client); serving through uvicorn (the API is tested in-process); and any real clinical data or real protocol text.

## Limitations

- Temporal qualifiers ("within 6 months", "stable dose for 3 months", "prior" vs "current" use) are not modelled. Medication rules check the current medication list only.
- "x ULN" thresholds, performance scales other than ECOG, and free-form clinical judgment criteria are sent to manual review on purpose.
- Diagnosis matching uses ICD-10 prefixes. A production system would map codes through a terminology service (e.g. SNOMED CT/ICD crosswalks).
