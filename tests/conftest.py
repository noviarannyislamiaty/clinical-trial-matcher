import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ctmatch.models import Criterion, Rule  # noqa: E402
from ctmatch.parser import RuleParser, parse_trial  # noqa: E402
from ctmatch.synth import build_trials  # noqa: E402


@pytest.fixture(scope="session")
def root():
    return ROOT


@pytest.fixture(scope="session")
def parser():
    return RuleParser()


@pytest.fixture(scope="session")
def trials():
    p = RuleParser()
    return [parse_trial(t, p) for t in build_trials()]


@pytest.fixture
def patient():
    return {
        "patient_id": "T-1",
        "age": 60,
        "sex": "F",
        "diagnoses": ["E11.9", "I10"],
        "medications": ["metformin", "lisinopril"],
        "labs": {"hba1c": 8.1, "egfr": 70, "alt": 30, "hemoglobin": 12.5, "platelets": 240,
                 "ldl": 120, "sbp": 150, "bmi": 31, "potassium": 4.4, "ntprobnp": None},
        "ecog": None,
        "pregnant": False,
    }


def crit(kind, *rules, text="test criterion"):
    return Criterion(id="C1", kind=kind, text=text, rules=list(rules))


@pytest.fixture
def make_crit():
    return crit


@pytest.fixture
def R():
    return Rule
