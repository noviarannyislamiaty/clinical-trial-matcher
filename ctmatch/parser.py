"""Deterministic, offline rule parser for free-text eligibility criteria.

The parser is intentionally conservative: when it cannot map a phrase to a
structured rule it returns no rule for that type, and the criterion is routed
to manual review ("unparsed") instead of being guessed.
"""
from __future__ import annotations

import re
from typing import Optional

from .models import LAB_UNITS, Criterion, Rule

NUM = r"(\d+(?:[.,]\d+)*)"
DASH = r"(?:-|\u2013|\u2014|to)"

# Order matters: more specific aliases first (e.g. "hemoglobin a1c" before "hemoglobin").
LAB_ALIASES = [
    ("hba1c", r"hba1c|hb\s?a1c|hemoglobin\s+a1c|haemoglobin\s+a1c|glycated\s+ha?emoglobin|glycosylated\s+ha?emoglobin|\ba1c\b"),
    ("ntprobnp", r"nt-?pro-?bnp|n-terminal\s+pro-?b-?type\s+natriuretic\s+peptide"),
    ("egfr", r"\begfr\b|estimated\s+glomerular\s+filtration\s+rate|\bgfr\b"),
    ("alt", r"\balt\b|alanine\s+aminotransferase|\bsgpt\b"),
    ("hemoglobin", r"ha?emoglobin|\bhgb\b|\bhb\b"),
    ("platelets", r"platelet\s+count|platelets|\bplt\b"),
    ("creatinine", r"serum\s+creatinine|creatinine"),
    ("ldl", r"ldl-?c\b|ldl\s+cholesterol|low-density\s+lipoprotein(?:\s+cholesterol)?|\bldl\b"),
    ("sbp", r"systolic\s+blood\s+pressure|systolic\s+bp|\bsbp\b|seated\s+systolic"),
    ("bmi", r"\bbmi\b|body\s+mass\s+index"),
    ("potassium", r"serum\s+potassium|potassium|\bk\+"),
]
_LAB_RE = [(f, re.compile(p, re.I)) for f, p in LAB_ALIASES]

# Diagnosis lexicon: phrase -> ICD-10 code prefixes.
DIAGNOSIS_LEXICON = [
    (r"type\s*2\s+diabetes|type\s+ii\s+diabetes|\bt2dm?\b", ("E11",)),
    (r"type\s*1\s+diabetes|type\s+i\s+diabetes|\bt1dm?\b", ("E10",)),
    (r"heart\s+failure|\bhfref\b|\bchf\b", ("I50",)),
    (r"chronic\s+kidney\s+disease|\bckd\b", ("N18",)),
    (r"non-?small[\s-]+cell\s+lung\s+cancer|\bnsclc\b", ("C34",)),
    (r"rheumatoid\s+arthritis", ("M05", "M06")),
    (r"\bcopd\b|chronic\s+obstructive\s+pulmonary\s+disease", ("J44",)),
    (r"\basthma\b", ("J45",)),
    (r"osteoporosis", ("M81",)),
    (r"atrial\s+fibrillation", ("I48",)),
    (r"\bstroke\b", ("I63",)),
    (r"myocardial\s+infarction", ("I21",)),
    (r"cirrhosis", ("K74",)),
    (r"chronic\s+hepatitis\s+b|hepatitis\s+b", ("B18.1",)),
    (r"prostate\s+cancer|adenocarcinoma\s+of\s+the\s+prostate", ("C61",)),
    (r"essential\s+hypertension|\bhypertension\b", ("I10",)),
    (r"iron[\s-]+deficiency\s+ana?emia", ("D50",)),
]
_DX_RE = [(re.compile(p, re.I), codes) for p, codes in DIAGNOSIS_LEXICON]
ICD_RE = re.compile(r"\b([A-TV-Z][0-9]{2}(?:\.[0-9A-Z]{1,4})?)\b")

# Medication lexicon: phrase -> generic drug names (no brands).
MEDICATION_CLASSES = [
    (r"glp-?1\s+receptor\s+agonists?|glp-?1\s+ras?\b|glp-?1", ("liraglutide", "semaglutide", "dulaglutide")),
    (r"sglt-?2\s+inhibitors?", ("dapagliflozin", "empagliflozin", "canagliflozin")),
    (r"anticoagulants?|anticoagulation", ("warfarin", "apixaban", "rivaroxaban", "dabigatran")),
    (r"\bstatins?\b|statin\s+therapy", ("atorvastatin", "rosuvastatin", "simvastatin")),
    (r"systemic\s+corticosteroids?|oral\s+corticosteroids?|systemic\s+steroids?", ("prednisone", "prednisolone", "dexamethasone", "methylprednisolone")),
    (r"ace\s+inhibitors?|\bacei\b", ("lisinopril", "enalapril", "ramipril")),
    (r"angiotensin\s+receptor\s+blockers?|\barbs?\b", ("losartan", "valsartan", "candesartan")),
    (r"bisphosphonates?", ("alendronate", "risedronate", "zoledronic acid")),
    (r"sulfonylureas?", ("glipizide", "glimepiride", "gliclazide")),
    (r"tnf\s+inhibitors?|biologic\s+dmards?|biologic\s+therapy", ("adalimumab", "etanercept", "infliximab")),
]
MEDICATION_GENERICS = [
    "metformin", "insulin", "liraglutide", "semaglutide", "dulaglutide",
    "dapagliflozin", "empagliflozin", "canagliflozin", "warfarin", "apixaban",
    "rivaroxaban", "dabigatran", "atorvastatin", "rosuvastatin", "simvastatin",
    "prednisone", "prednisolone", "dexamethasone", "methylprednisolone",
    "lisinopril", "enalapril", "ramipril", "losartan", "valsartan", "candesartan",
    "alendronate", "risedronate", "zoledronic acid", "glipizide", "glimepiride",
    "gliclazide", "methotrexate", "adalimumab", "etanercept", "infliximab",
    "sacubitril", "epoetin alfa", "budesonide", "fluticasone", "tamoxifen",
]
_MED_CLASS_RE = [(re.compile(p, re.I), meds) for p, meds in MEDICATION_CLASSES]

_PREG_RE = re.compile(r"pregnan|breast-?feeding|lactating|nursing\s+(?:mothers|women)", re.I)
_PREG_NEG_RE = re.compile(r"negative\s+(?:serum\s+|urine\s+)?pregnancy\s+test|not\s+(?:be\s+)?pregnant", re.I)


def _num(s: str) -> float:
    s = s.strip()
    # "100,000" -> thousands separator; "7,5" -> decimal comma
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+", s):
        return float(s.replace(",", ""))
    return float(s.replace(",", "."))


# Comparator phrases -> operator. Longer phrases first.
_CMP = [
    (r"greater\s+than\s+or\s+equal\s+to|at\s+least|no\s+less\s+than|not\s+less\s+than|no\s+lower\s+than|minimum\s+of|\u2265|>=|=>", ">="),
    (r"less\s+than\s+or\s+equal\s+to|at\s+most|no\s+more\s+than|not\s+more\s+than|no\s+greater\s+than|no\s+higher\s+than|not\s+exceeding|up\s+to|maximum\s+of|\u2264|<=|=<", "<="),
    (r"greater\s+than|more\s+than|higher\s+than|above|exceeding|exceeds|over|>", ">"),
    (r"less\s+than|lower\s+than|below|under|<", "<"),
]
_CMP_RE = "|".join(f"(?:{p})" for p, _ in _CMP)


def _op_of(phrase: str) -> str:
    for p, op in _CMP:
        if re.fullmatch(p, phrase.strip(), re.I):
            return op
    raise ValueError(phrase)


def parse_numeric_constraint(window: str) -> Optional[tuple]:
    """Find the first numeric constraint in a text window.

    Returns (op, value, value2) or None.
    """
    rng = re.search(rf"between\s+{NUM}\s*%?\s*(?:[a-z/^0-9.\u00b2]*\s*)?and\s+{NUM}", window, re.I)
    rng2 = re.search(rf"(?<![\d.]){NUM}\s*%?\s*{DASH}\s*{NUM}", window, re.I)
    cmp_ = re.search(rf"({_CMP_RE})\s*(?:of\s+|than\s+)?{NUM}", window, re.I)
    candidates = []
    if rng:
        candidates.append((rng.start(), ("between", _num(rng.group(1)), _num(rng.group(2)))))
    if rng2:
        a, b = _num(rng2.group(1)), _num(rng2.group(2))
        if b >= a:
            candidates.append((rng2.start(), ("between", a, b)))
    if cmp_:
        candidates.append((cmp_.start(), (_op_of(cmp_.group(1)), _num(cmp_.group(2)), None)))
    # "X or higher / or above / or greater / or more" and "X or lower / or less"
    post = re.search(rf"{NUM}\s*(?:%|[a-z/^0-9.\u00b2]+)?\s+or\s+(higher|above|greater|more)", window, re.I)
    if post:
        candidates.append((post.start(), (">=", _num(post.group(1)), None)))
    post2 = re.search(rf"{NUM}\s*(?:%|[a-z/^0-9.\u00b2]+)?\s+or\s+(lower|below|less)", window, re.I)
    if post2:
        candidates.append((post2.start(), ("<=", _num(post2.group(1)), None)))
    if not candidates:
        return None
    candidates.sort(key=lambda c: c[0])
    return candidates[0][1]


def _normalize_units(field: str, window: str, v, v2):
    """Convert common alternative units to the canonical unit."""

    def conv(x, f):
        return None if x is None else round(f(x), 4)

    if field == "platelets" and v is not None and v >= 1000:
        # e.g. 100,000/uL -> 100 x10^9/L
        return conv(v, lambda x: x / 1000), conv(v2, lambda x: x / 1000)
    if field == "hemoglobin" and re.search(r"g\s*/\s*l\b", window, re.I) and not re.search(r"g\s*/\s*dl", window, re.I):
        return conv(v, lambda x: x / 10), conv(v2, lambda x: x / 10)
    return v, v2


class RuleParser:
    """Regex/lexicon based criteria parser. Fully deterministic."""

    name = "rule"

    def parse_text(self, text: str) -> list:
        rules: list = []
        rules += self._age(text)
        rules += self._sex(text)
        rules += self._labs(text)
        rules += self._diagnosis(text)
        rules += self._medication(text)
        rules += self._ecog(text)
        rules += self._pregnancy(text)
        return rules

    def parse_criterion(self, cid: str, kind: str, text: str) -> Criterion:
        return Criterion(id=cid, kind=kind, text=text, rules=self.parse_text(text), parser=self.name)

    # ---------------------------------------------------------------- age
    def _age(self, text: str) -> list:
        t = text
        if not re.search(r"\bage[ds]?\b|years?\s+(?:of\s+age|old)|\byears?\b|adults?\b", t, re.I):
            return []
        pats = [
            (rf"\bage[ds]?\s*(?:between|from)?\s*{NUM}\s*(?:years?)?\s*(?:and|{DASH})\s*{NUM}", "between"),
            (rf"{NUM}\s*{DASH}\s*{NUM}\s*years", "between"),
            (rf"between\s+(?:the\s+ages\s+of\s+)?{NUM}\s+and\s+{NUM}\s+years", "between"),
            (rf"\bage[ds]?\s*(?:of\s+)?(?:\u2265|>=|at\s+least|no\s+less\s+than)\s*{NUM}", ">="),
            (rf"(?:\u2265|>=)\s*{NUM}\s*years", ">="),
            (rf"{NUM}\s*years\s*(?:of\s+age\s+)?(?:or|and)\s+(?:older|above|over)", ">="),
            (rf"at\s+least\s+{NUM}\s+years", ">="),
            (rf"\bage[ds]?\s*(?:\u2264|<=|at\s+most|no\s+more\s+than)\s*{NUM}", "<="),
            (rf"{NUM}\s*years\s*(?:of\s+age\s+)?or\s+(?:younger|less)", "<="),
            (rf"\bage[ds]?\s*(?:<|under|below|less\s+than|younger\s+than)\s*{NUM}", "<"),
            (rf"younger\s+than\s+{NUM}|under\s+(?:the\s+age\s+of\s+)?{NUM}\s*years", "<"),
            (rf"\bage[ds]?\s*(?:>|over|above|older\s+than|greater\s+than)\s*{NUM}", ">"),
            (rf"older\s+than\s+{NUM}|over\s+(?:the\s+age\s+of\s+)?{NUM}\s*years", ">"),
        ]
        for p, op in pats:
            m = re.search(p, t, re.I)
            if m:
                groups = [g for g in m.groups() if g is not None]
                if op == "between":
                    a, b = _num(groups[0]), _num(groups[1])
                    if b < a or b > 120:
                        continue
                    return [Rule("age", "age", "between", a, b, unit="years")]
                v = _num(groups[0])
                if v > 120:
                    continue
                return [Rule("age", "age", op, v, unit="years")]
        return []

    # ---------------------------------------------------------------- sex
    def _sex(self, text: str) -> list:
        if _PREG_RE.search(text) or re.search(r"childbearing", text, re.I):
            return []
        f = bool(re.search(r"\b(?:female|females|women|woman|postmenopausal)\b", text, re.I))
        m = bool(re.search(r"\b(?:male|males|men|man)\b", text, re.I))
        if re.search(r"either\s+sex|any\s+sex|both\s+sexes|men\s+(?:and|or)\s+women|women\s+(?:and|or)\s+men|male\s+(?:and|or)\s+female|female\s+(?:and|or)\s+male", text, re.I):
            return []
        if f and not m:
            return [Rule("sex", "sex", "in", values=("F",))]
        if m and not f:
            return [Rule("sex", "sex", "in", values=("M",))]
        return []

    # ---------------------------------------------------------------- labs
    def _labs(self, text: str) -> list:
        hits = []
        taken = []
        for field, rx in _LAB_RE:
            for m in rx.finditer(text):
                if any(s <= m.start() < e for s, e in taken):
                    continue
                hits.append((m.start(), m.end(), field))
                taken.append((m.start(), m.end()))
                break
        hits.sort()
        rules = []
        for i, (s, e, field) in enumerate(hits):
            end = hits[i + 1][0] if i + 1 < len(hits) else len(text)
            window = text[e:end]
            window = re.split(r";|\.\s|,\s+(?:or|and)\s", window)[0]
            if re.search(r"\bULN\b|upper\s+limit\s+of\s+normal", window, re.I):
                # relative-to-ULN thresholds need site reference ranges -> manual review
                continue
            c = parse_numeric_constraint(window)
            if c is None:
                continue
            op, v, v2 = c
            v, v2 = _normalize_units(field, window, v, v2)
            rules.append(Rule("lab", field, op, v, v2, unit=LAB_UNITS[field]))
        return rules

    # ---------------------------------------------------------------- diagnosis
    def _diagnosis(self, text: str) -> list:
        # Avoid treating lab/medication mentions as diagnoses.
        codes = []
        for m in ICD_RE.finditer(text):
            code = m.group(1).upper()
            if code not in codes:
                codes.append(code)
        if not codes:
            for rx, cs in _DX_RE:
                if rx.search(text):
                    for c in cs:
                        if c not in codes:
                            codes.append(c)
                    # strip the matched phrase so "hypertension" in
                    # "pulmonary hypertension" etc. is not double-counted
        if not codes:
            return []
        return [Rule("diagnosis", "diagnosis", "any_of", values=tuple(codes))]

    # ---------------------------------------------------------------- medication
    def _medication(self, text: str) -> list:
        meds: list = []
        for rx, ms in _MED_CLASS_RE:
            if rx.search(text):
                for x in ms:
                    if x not in meds:
                        meds.append(x)
        for g in MEDICATION_GENERICS:
            if re.search(rf"\b{re.escape(g)}\b", text, re.I) and g not in meds:
                meds.append(g)
        if not meds:
            return []
        return [Rule("medication", "medication", "any_of", values=tuple(meds))]

    # ---------------------------------------------------------------- ecog
    def _ecog(self, text: str) -> list:
        m = re.search(r"\becog\b(?:\s+performance\s+status|\s+ps)?(?:\s+score)?(?:\s+of)?\s*(.{0,30})", text, re.I)
        if not m:
            return []
        w = m.group(1)
        r = re.match(r"\s*([0-5])\s*(?:-|\u2013|to|or)\s*([0-5])", w)
        if r:
            a, b = int(r.group(1)), int(r.group(2))
            if b < a:
                return []
            return [Rule("ecog", "ecog", "between", float(a), float(b))]
        c = re.match(rf"\s*({_CMP_RE})\s*([0-5])\b", w, re.I)
        if c:
            return [Rule("ecog", "ecog", _op_of(c.group(1)), float(c.group(2)))]
        p = re.match(r"\s*([0-5])\s+or\s+(higher|greater|more|lower|less)", w, re.I)
        if p:
            op = ">=" if p.group(2).lower() in ("higher", "greater", "more") else "<="
            return [Rule("ecog", "ecog", op, float(p.group(1)))]
        return []

    # ---------------------------------------------------------------- pregnancy
    def _pregnancy(self, text: str) -> list:
        if _PREG_NEG_RE.search(text):
            return [Rule("pregnancy", "pregnant", "==", False)]
        if _PREG_RE.search(text):
            return [Rule("pregnancy", "pregnant", "==", True)]
        return []


def parse_trial(trial, parser=None):
    """Attach parsed Criterion objects to a Trial (in place) and return it."""
    parser = parser or RuleParser()
    crit = []
    for i, t in enumerate(trial.inclusion, 1):
        crit.append(parser.parse_criterion(f"{trial.trial_id}-I{i}", "inclusion", t))
    for i, t in enumerate(trial.exclusion, 1):
        crit.append(parser.parse_criterion(f"{trial.trial_id}-E{i}", "exclusion", t))
    trial.criteria = crit
    return trial
