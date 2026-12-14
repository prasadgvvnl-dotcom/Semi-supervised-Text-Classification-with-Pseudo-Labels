"""Smoke test: the exported model loads offline and returns a valid prediction."""
from pathlib import Path

from inference import Predictor

ROOT = Path(__file__).resolve().parents[1]


def test_model_loads_and_predicts():
    predictor = Predictor(ROOT / "model")
    out = predictor.predict("Oil prices rose sharply after the central bank raised interest rates.")
    assert out["label"] in predictor.classes
    assert abs(sum(out["probabilities"].values()) - 1) < 1e-3
    assert 0 <= out["confidence"] <= 1
