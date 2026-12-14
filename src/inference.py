"""Loads the exported artefacts once and predicts on CPU. Used for the parity check and by the Flask app."""
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from model import build_model
from preprocessing import Preprocessor


class Predictor:
    def __init__(self, export_dir, device="cpu"):
        export_dir = Path(export_dir)
        self.config = json.loads((export_dir / "config.json").read_text())
        self.classes = json.loads((export_dir / "classes.json").read_text())
        self.device = torch.device(device)
        self.preprocess = Preprocessor(self.config)
        self.tokenizer = AutoTokenizer.from_pretrained(export_dir / "tokenizer")
        self.model = build_model(self.config, self.classes, pretrained=False,
                                 hf_config_dir=export_dir / "hf_config")
        state = torch.load(export_dir / "best_model.pth", map_location=self.device)
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()

    @torch.no_grad()
    def predict(self, text):
        clean = self.preprocess(text)
        enc = self.tokenizer(clean, truncation=True, max_length=self.config["max_len"], return_tensors="pt").to(self.device)
        probs = torch.softmax(self.model(**enc).logits.float(), dim=-1)[0].cpu().tolist()
        top = max(range(len(probs)), key=probs.__getitem__)
        return {"label": self.classes[top], "confidence": probs[top],
                "probabilities": dict(zip(self.classes, probs)),
                "low_confidence": probs[top] < self.config.get("low_confidence", 0.6)}
