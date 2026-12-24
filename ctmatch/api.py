"""FastAPI service. Run: uvicorn ctmatch.api:app --reload"""
from __future__ import annotations

from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import DISCLAIMER, __version__
from .llm_adapter import ValidationError, validate_payload
from .parser import RuleParser
from .pipeline import DATA, load_parsed_trials
from .ranking import rank_trials
from .synth import load_patients


class PatientIn(BaseModel):
    patient_id: str = "ad-hoc"
    age: Optional[float] = None
    sex: Optional[str] = Field(None, pattern="^[FMfm]$")
    diagnoses: Optional[list[str]] = None
    medications: Optional[list[str]] = None
    labs: dict[str, Optional[float]] = Field(default_factory=dict)
    ecog: Optional[int] = Field(None, ge=0, le=5)
    pregnant: Optional[bool] = None


class ParseIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)


def create_app(data_dir=DATA) -> FastAPI:
    app = FastAPI(title="Clinical Trial Pre-Screening (synthetic demo)", version=__version__,
                  description=DISCLAIMER)
    trials = load_parsed_trials(data_dir)
    trial_map = {t.trial_id: t for t in trials}
    patients = {p["patient_id"]: p for p in load_patients(data_dir / "patients.json")}
    parser = RuleParser()

    @app.get("/health")
    def health():
        return {"status": "ok", "trials": len(trials), "patients": len(patients), "version": __version__}

    @app.get("/disclaimer")
    def disclaimer():
        return {"disclaimer": DISCLAIMER}

    @app.get("/trials")
    def list_trials():
        return [{"trial_id": t.trial_id, "title": t.title, "phase": t.phase, "condition": t.condition,
                 "n_criteria": len(t.criteria), "n_unparsed": sum(not c.parsed for c in t.criteria)} for t in trials]

    @app.get("/trials/{trial_id}/rules")
    def trial_rules(trial_id: str):
        t = trial_map.get(trial_id)
        if t is None:
            raise HTTPException(404, f"unknown trial {trial_id}")
        return {"trial_id": trial_id, "criteria": [c.to_dict() for c in t.criteria]}

    @app.post("/parse")
    def parse(body: ParseIn):
        rules = parser.parse_text(body.text)
        return {"text": body.text, "parsed": bool(rules), "rules": [r.to_dict() for r in rules]}

    @app.post("/validate-llm-output")
    def validate_llm(payload: dict):
        try:
            rules = validate_payload(payload)
        except ValidationError as e:
            raise HTTPException(422, str(e))
        return {"valid": True, "rules": [r.to_dict() for r in rules]}

    def _ranked(p: dict, top_k: int):
        ranked = rank_trials(p, trials, top_k=top_k)
        return {"disclaimer": DISCLAIMER, "patient_id": p["patient_id"], "matches": [m.to_dict() for m in ranked]}

    @app.post("/match")
    def match(patient: PatientIn, top_k: int = 3):
        p = patient.model_dump()
        if p["sex"]:
            p["sex"] = p["sex"].upper()
        return _ranked(p, top_k)

    @app.get("/patients/{patient_id}/matches")
    def patient_matches(patient_id: str, top_k: int = 3):
        p = patients.get(patient_id)
        if p is None:
            raise HTTPException(404, f"unknown patient {patient_id}")
        return _ranked(p, top_k)

    return app


app = create_app()
