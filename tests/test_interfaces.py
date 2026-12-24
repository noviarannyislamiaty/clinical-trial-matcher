import json
import shutil

import pytest
from fastapi.testclient import TestClient

from ctmatch import DISCLAIMER
from ctmatch.api import create_app
from ctmatch.cli import main
from ctmatch.pipeline import run_all


@pytest.fixture(scope="module")
def client(root):
    return TestClient(create_app(root / "data"))


def test_health(client):
    r = client.get("/health").json()
    assert r["status"] == "ok" and r["trials"] == 12 and r["patients"] == 400


def test_disclaimer(client):
    assert "not medical advice" in client.get("/disclaimer").json()["disclaimer"]


def test_list_trials(client):
    ts = client.get("/trials").json()
    assert len(ts) == 12 and sum(t["n_unparsed"] for t in ts) == 5


def test_trial_rules_and_404(client):
    assert client.get("/trials/MVR-HF-303/rules").json()["criteria"][2]["rules"][0]["field"] == "ntprobnp"
    assert client.get("/trials/NOPE/rules").status_code == 404


def test_parse_endpoint(client):
    r = client.post("/parse", json={"text": "ECOG performance status 0-1"}).json()
    assert r["parsed"] and r["rules"][0]["type"] == "ecog"
    assert client.post("/parse", json={"text": ""}).status_code == 422


def test_validate_llm_output_endpoint(client):
    ok = {"rules": [{"type": "age", "field": "age", "op": ">=", "value": 18, "value2": None, "values": [], "unit": None}]}
    assert client.post("/validate-llm-output", json=ok).json()["valid"]
    assert client.post("/validate-llm-output", json={"rules": [{"type": "age"}]}).status_code == 422


def test_match_adhoc_patient(client):
    body = {"age": 60, "sex": "m", "diagnoses": ["E11.9"], "medications": ["metformin"],
            "labs": {"hba1c": 8.0, "egfr": 80, "alt": 25}}
    r = client.post("/match?top_k=2", json=body).json()
    assert r["disclaimer"] == DISCLAIMER and len(r["matches"]) == 2
    assert r["matches"][0]["trial_id"] == "MVR-T2D-101"


def test_match_rejects_bad_sex(client):
    assert client.post("/match", json={"sex": "X"}).status_code == 422


def test_patient_matches(client):
    r = client.get("/patients/SYN-0004/matches?top_k=3").json()
    assert len(r["matches"]) == 3 and r["matches"][0]["explanations"]
    assert client.get("/patients/SYN-9999/matches").status_code == 404


def test_cli_parse(capsys):
    assert main(["parse", "Age 18 to 75 years"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["rules"][0]["op"] == "between"


def test_cli_parse_offline_llm(capsys):
    assert main(["parse", "Pregnant women", "--llm", "offline"]) == 0
    assert json.loads(capsys.readouterr().out)["rules"][0]["field"] == "pregnant"


def test_cli_match(capsys):
    assert main(["match", "--patient", "SYN-0004", "--top-k", "2", "--explain"]) == 0
    out = capsys.readouterr().out
    assert "DISCLAIMER" in out and "[MET]" in out and out.count("score=") == 2


def test_cli_match_unknown_patient():
    assert main(["match", "--patient", "NOPE"]) == 2


def test_cli_evaluate_parser(capsys):
    assert main(["evaluate-parser"]) == 0
    assert "| **micro** |" in capsys.readouterr().out


def test_cli_generate(tmp_path, capsys):
    assert main(["generate-data", "--data-dir", str(tmp_path), "--n", "10"]) == 0
    assert (tmp_path / "patients.csv").exists()


def test_run_all_outputs(root, tmp_path):
    data = tmp_path / "data"
    shutil.copytree(root / "data", data)
    s = run_all(data, tmp_path / "out", tmp_path / "docs")
    assert s["n_pairs"] == 4800 and sum(s["categories"].values()) == 4800
    f = list(s["funnel"].values())
    assert f == sorted(f, reverse=True)
    assert f[-1] == s["categories"]["potential_match"]
    assert s["review_queue_rows"] == s["categories"]["potential_match"] + s["categories"]["needs_data"]
    for name in ("review_queue.csv", "all_matches.csv", "top3_per_patient.json", "parsed_trials.json",
                 "parser_eval.md", "summary.json", "parser_eval_test.json"):
        assert (tmp_path / "out" / name).exists(), name
    png = (tmp_path / "docs" / "match_funnel.png").read_bytes()
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    from PIL import Image
    assert Image.open(tmp_path / "docs" / "parser_metrics_test.png").size[0] > 500


def test_run_all_is_reproducible(root, tmp_path):
    s1 = run_all(root / "data", tmp_path / "a", tmp_path / "da")
    s2 = run_all(root / "data", tmp_path / "b", tmp_path / "db")
    assert s1 == s2
    assert (tmp_path / "a" / "review_queue.csv").read_text() == (tmp_path / "b" / "review_queue.csv").read_text()
