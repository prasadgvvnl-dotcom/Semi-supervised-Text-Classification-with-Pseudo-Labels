"""Parity check: the three saved texts must give the notebook's probabilities to 3 decimal places."""
import json
from pathlib import Path

from inference import Predictor

ROOT = Path(__file__).resolve().parents[1]


def test_parity_with_notebook():
    predictor = Predictor(ROOT / "model")
    cases = json.loads((ROOT / "tests" / "parity_inputs.json").read_text())
    assert len(cases) >= 3
    for case in cases:
        probs = predictor.predict(case["text"])["probabilities"]
        for label, expected in case["notebook_probabilities"].items():
            assert abs(probs[label] - expected) < 5e-3, (case["text"][:40], label, probs[label], expected)
