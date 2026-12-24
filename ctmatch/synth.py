"""Synthetic data: fictional trials and fully synthetic patients (no real PHI).

Fictional entities: "Meridian Vale Research Hospital" (site) and
"Aurelith Therapeutics" (sponsor). Any resemblance to real organizations is
coincidental.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .models import Trial

SPONSOR = "Aurelith Therapeutics (fictional)"
SITE = "Meridian Vale Research Hospital (fictional)"

TRIAL_SPECS = [
    {
        "trial_id": "MVR-T2D-101", "phase": "Phase 2", "condition": "Type 2 diabetes",
        "title": "Oral add-on agent AUR-201 for type 2 diabetes inadequately controlled on metformin",
        "inclusion": [
            "Age 18 to 75 years",
            "Diagnosis of type 2 diabetes mellitus (ICD-10 E11)",
            "HbA1c between 7.0% and 10.5% at screening",
            "On a stable dose of metformin for at least 3 months",
            "eGFR \u2265 45 mL/min/1.73m\u00b2",
        ],
        "exclusion": [
            "Current use of insulin",
            "Type 1 diabetes (E10)",
            "ALT > 120 U/L",
            "Pregnant or breastfeeding women",
            "Unable or unwilling to perform home glucose monitoring",
        ],
    },
    {
        "trial_id": "MVR-CKD-202", "phase": "Phase 3", "condition": "Chronic kidney disease",
        "title": "AUR-310 to slow progression of chronic kidney disease",
        "inclusion": [
            "Adults aged 40-80 years",
            "Chronic kidney disease (N18)",
            "eGFR between 20 and 60 mL/min/1.73m\u00b2",
            "Receiving an ACE inhibitor or angiotensin receptor blocker",
        ],
        "exclusion": [
            "Serum potassium > 5.5 mmol/L",
            "Systolic blood pressure > 170 mmHg",
            "Pregnancy",
            "Planned kidney transplant within 6 months",
        ],
    },
    {
        "trial_id": "MVR-HF-303", "phase": "Phase 2", "condition": "Heart failure",
        "title": "AUR-415 in chronic heart failure with elevated natriuretic peptides",
        "inclusion": [
            "Age \u2265 50 years",
            "Documented heart failure (I50)",
            "NT-proBNP \u2265 600 pg/mL",
        ],
        "exclusion": [
            "Systolic blood pressure < 95 mmHg",
            "eGFR < 30 mL/min/1.73m\u00b2",
            "Serum potassium > 5.0 mmol/L",
            "Pregnant or lactating",
        ],
    },
    {
        "trial_id": "MVR-NSCLC-404", "phase": "Phase 2", "condition": "Non-small cell lung cancer",
        "title": "AUR-520 plus standard therapy in advanced non-small cell lung cancer",
        "inclusion": [
            "Age 18 years or older",
            "Histologically confirmed non-small cell lung cancer (C34)",
            "ECOG performance status 0-1",
            "Hemoglobin \u2265 9.0 g/dL",
            "Platelet count \u2265 100,000/\u00b5L",
        ],
        "exclusion": [
            "Pregnancy or breastfeeding",
            "ALT > 150 U/L",
            "Current treatment with systemic corticosteroids",
            "Life expectancy of less than 12 weeks in the investigator's judgment",
        ],
    },
    {
        "trial_id": "MVR-RA-505", "phase": "Phase 3", "condition": "Rheumatoid arthritis",
        "title": "AUR-612 for rheumatoid arthritis with inadequate response to methotrexate",
        "inclusion": [
            "Age between 18 and 70 years",
            "Rheumatoid arthritis (M05 or M06)",
            "Currently receiving methotrexate",
        ],
        "exclusion": [
            "Prior treatment with a TNF inhibitor",
            "Chronic hepatitis B (B18.1)",
            "ALT > 100 U/L",
            "Pregnant or breastfeeding",
        ],
    },
    {
        "trial_id": "MVR-OST-606", "phase": "Phase 3", "condition": "Osteoporosis",
        "title": "AUR-707 bone-forming agent in postmenopausal osteoporosis",
        "inclusion": [
            "Postmenopausal women aged 55 to 85 years",
            "Osteoporosis (M81)",
        ],
        "exclusion": [
            "Current bisphosphonate therapy",
            "eGFR < 35 mL/min/1.73m\u00b2",
            "History of hip fracture within the previous 12 months",
        ],
    },
    {
        "trial_id": "MVR-HTN-707", "phase": "Phase 2", "condition": "Hypertension",
        "title": "AUR-118 for uncontrolled essential hypertension",
        "inclusion": [
            "Age 30-79 years",
            "Essential hypertension (I10)",
            "Seated systolic blood pressure between 140 and 179 mmHg",
        ],
        "exclusion": [
            "Heart failure (I50)",
            "eGFR < 45 mL/min/1.73m\u00b2",
            "Pregnant women",
        ],
    },
    {
        "trial_id": "MVR-AF-808", "phase": "Phase 3", "condition": "Atrial fibrillation",
        "title": "AUR-833 for stroke prevention in anticoagulant-naive atrial fibrillation",
        "inclusion": [
            "Aged \u2265 65 years",
            "Atrial fibrillation (I48)",
        ],
        "exclusion": [
            "Current anticoagulant therapy",
            "Hemoglobin < 10 g/dL",
            "Platelet count < 100 x10^9/L",
        ],
    },
    {
        "trial_id": "MVR-COPD-909", "phase": "Phase 2", "condition": "COPD",
        "title": "Inhaled AUR-940 in moderate chronic obstructive pulmonary disease",
        "inclusion": [
            "Age 40 to 80 years",
            "Chronic obstructive pulmonary disease (J44)",
        ],
        "exclusion": [
            "Current diagnosis of asthma (J45)",
            "Systemic corticosteroids within the last 4 weeks",
            "BMI > 40 kg/m\u00b2",
        ],
    },
    {
        "trial_id": "MVR-PCA-110", "phase": "Phase 2", "condition": "Prostate cancer",
        "title": "AUR-1010 in metastatic prostate cancer",
        "inclusion": [
            "Men aged 45 years or older",
            "Adenocarcinoma of the prostate (C61)",
            "ECOG performance status \u2264 2",
        ],
        "exclusion": [
            "ALT > 120 U/L",
            "Platelet count < 100 x10^9/L",
            "Brain metastases requiring active treatment",
        ],
    },
    {
        "trial_id": "MVR-LIP-111", "phase": "Phase 3", "condition": "Hypercholesterolemia",
        "title": "AUR-1120 for LDL lowering on top of statin therapy",
        "inclusion": [
            "Age 18-80 years",
            "LDL cholesterol \u2265 130 mg/dL",
            "On stable statin therapy",
        ],
        "exclusion": [
            "ALT > 120 U/L",
            "Cirrhosis (K74)",
            "Pregnant or breastfeeding women",
        ],
    },
    {
        "trial_id": "MVR-OB-112", "phase": "Phase 2", "condition": "Obesity",
        "title": "AUR-1200 weight management study",
        "inclusion": [
            "Age 18-65 years",
            "BMI between 30 and 45 kg/m\u00b2",
        ],
        "exclusion": [
            "Type 1 diabetes (E10)",
            "Current use of a GLP-1 receptor agonist",
            "Pregnant or breastfeeding",
        ],
    },
]


def build_trials() -> list:
    return [Trial(sponsor=SPONSOR, site=SITE, **spec) for spec in TRIAL_SPECS]


# --------------------------------------------------------------------- patients
CONDITIONS = {
    # code, prevalence weight, typical meds (with probability)
    "E11": (0.30, [("metformin", 0.8), ("insulin", 0.2), ("empagliflozin", 0.2), ("semaglutide", 0.12), ("glimepiride", 0.15)]),
    "I10": (0.35, [("lisinopril", 0.4), ("losartan", 0.35)]),
    "N18": (0.12, [("lisinopril", 0.4), ("losartan", 0.3), ("epoetin alfa", 0.1)]),
    "I50": (0.10, [("sacubitril", 0.4), ("valsartan", 0.4), ("lisinopril", 0.2)]),
    "C34": (0.07, [("dexamethasone", 0.2)]),
    "M06": (0.07, [("methotrexate", 0.75), ("adalimumab", 0.2), ("prednisone", 0.25)]),
    "M81": (0.08, [("alendronate", 0.35)]),
    "I48": (0.08, [("apixaban", 0.4), ("warfarin", 0.15)]),
    "J44": (0.08, [("budesonide", 0.5), ("prednisone", 0.15)]),
    "J45": (0.06, [("fluticasone", 0.6)]),
    "C61": (0.05, []),
    "E78": (0.20, [("atorvastatin", 0.55), ("rosuvastatin", 0.25)]),
    "E66": (0.18, [("semaglutide", 0.1)]),
    "K74": (0.02, []),
    "E10": (0.02, [("insulin", 1.0)]),
    "B18.1": (0.02, []),
}


def _r(x, nd=1):
    return float(round(float(x), nd))


def generate_patients(n: int = 400, seed: int = 42) -> list:
    rng = np.random.default_rng(seed)
    codes = list(CONDITIONS)
    patients = []
    for i in range(1, n + 1):
        sex = "F" if rng.random() < 0.52 else "M"
        age = int(np.clip(rng.normal(58, 15), 18, 92))
        dx = []
        for c in codes:
            w = CONDITIONS[c][0]
            if c == "C61" and sex == "F":
                continue
            if c == "M81":
                w = w * (2.5 if sex == "F" and age >= 55 else 0.2)
            if c in ("I50", "I48", "C34", "C61", "N18") and age < 45:
                w *= 0.15
            if rng.random() < w:
                dx.append(c)
        if "E10" in dx and "E11" in dx:
            dx.remove("E11")
        # finer ICD codes for some conditions
        refine = {"E11": ["E11", "E11.9", "E11.65"], "N18": ["N18.3", "N18.4", "N18.2"], "I50": ["I50.2", "I50.9"],
                  "C34": ["C34.1", "C34.9"], "M06": ["M06.9", "M05.7"], "J44": ["J44.9"], "I48": ["I48.91", "I48.0"]}
        dx = [str(rng.choice(refine[c])) if c in refine else c for c in dx]
        base = lambda code: any(d == code or d.startswith(code) for d in dx)  # noqa: E731

        meds = []
        for c in codes:
            if base(c):
                for med, p in CONDITIONS[c][1]:
                    if rng.random() < p and med not in meds:
                        meds.append(med)

        labs = {}
        labs["hba1c"] = _r(rng.normal(8.3, 1.3) if (base("E11") or base("E10")) else rng.normal(5.5, 0.4))
        egfr_mu = 42 if base("N18") else (65 if base("I50") else 88)
        labs["egfr"] = _r(np.clip(rng.normal(egfr_mu - 0.3 * max(age - 50, 0), 14), 8, 130), 0)
        labs["alt"] = _r(np.clip(rng.lognormal(3.2, 0.45) * (2.2 if base("K74") else 1), 5, 400), 0)
        labs["hemoglobin"] = _r(np.clip(rng.normal(12.6 if sex == "F" else 14.0, 1.4) - (1.4 if base("N18") or base("C34") else 0), 6, 18))
        labs["platelets"] = _r(np.clip(rng.normal(250, 65) - (60 if base("K74") else 0), 30, 600), 0)
        labs["ldl"] = _r(np.clip(rng.normal(150 if base("E78") else 110, 30) - (35 if ("atorvastatin" in meds or "rosuvastatin" in meds) else 0), 40, 260), 0)
        labs["sbp"] = _r(np.clip(rng.normal(150 if base("I10") else 124, 13) - (12 if base("I50") else 0), 85, 210), 0)
        labs["bmi"] = _r(np.clip(rng.normal(34 if base("E66") else 27, 4.5), 16, 55))
        labs["potassium"] = _r(np.clip(rng.normal(4.6 if base("N18") else 4.3, 0.45), 2.8, 6.8))
        labs["ntprobnp"] = _r(np.clip(rng.lognormal(7.2, 0.7) if base("I50") else rng.lognormal(4.5, 0.8), 10, 30000), 0)

        # missingness (MCAR-ish, higher for specialist labs)
        miss_p = {"hba1c": 0.10, "egfr": 0.08, "alt": 0.10, "hemoglobin": 0.06, "platelets": 0.08,
                  "ldl": 0.15, "sbp": 0.05, "bmi": 0.06, "potassium": 0.10, "ntprobnp": 0.55}
        if base("I50"):
            miss_p["ntprobnp"] = 0.15
        for k, p in miss_p.items():
            if rng.random() < p:
                labs[k] = None

        oncology = base("C34") or base("C61")
        ecog = int(rng.choice([0, 1, 2, 3], p=[0.35, 0.4, 0.17, 0.08])) if (oncology and rng.random() < 0.85) or rng.random() < 0.08 else None
        pregnant = False
        if sex == "F":
            if age <= 50:
                pregnant = None if rng.random() < 0.35 else bool(rng.random() < 0.06)
            else:
                pregnant = False
        patients.append({
            "patient_id": f"SYN-{i:04d}",
            "age": age,
            "sex": sex,
            "diagnoses": dx if rng.random() > 0.03 else None,
            "medications": meds if rng.random() > 0.05 else None,
            "labs": labs,
            "ecog": ecog,
            "pregnant": pregnant,
            "synthetic": True,
        })
    return patients


def patients_to_frame(patients: list):
    import pandas as pd

    rows = []
    for p in patients:
        row = {k: p[k] for k in ("patient_id", "age", "sex", "ecog", "pregnant")}
        row["diagnoses"] = "" if p["diagnoses"] is None else ";".join(p["diagnoses"])
        row["diagnoses_recorded"] = p["diagnoses"] is not None
        row["medications"] = "" if p["medications"] is None else ";".join(p["medications"])
        row["medications_recorded"] = p["medications"] is not None
        for k, v in p["labs"].items():
            row[f"lab_{k}"] = v
        rows.append(row)
    return pd.DataFrame(rows)


def save_dataset(out_dir: str | Path, n: int = 400, seed: int = 42) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    trials = build_trials()
    patients = generate_patients(n, seed)
    (out / "trials.json").write_text(json.dumps([t.to_dict() for t in trials], indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "patients.json").write_text(json.dumps(patients, indent=2), encoding="utf-8")
    patients_to_frame(patients).to_csv(out / "patients.csv", index=False)
    return {"trials": len(trials), "patients": len(patients), "seed": seed}


def load_trials(path: str | Path) -> list:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Trial(**d) for d in data]


def load_patients(path: str | Path) -> list:
    return json.loads(Path(path).read_text(encoding="utf-8"))
