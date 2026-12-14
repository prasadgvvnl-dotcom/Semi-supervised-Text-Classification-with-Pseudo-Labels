"""Builds the DistilBERT classifier.

Training (notebook): weights come from the Hugging Face hub.
Serving (Flask app): architecture and weights come from exported files only, with no internet.
"""
from transformers import AutoConfig, AutoModelForSequenceClassification


def build_model(config, classes, pretrained=True, hf_config_dir=None):
    if pretrained:
        return AutoModelForSequenceClassification.from_pretrained(
            config["model_name"], num_labels=len(classes),
            id2label=dict(enumerate(classes)), label2id={c: i for i, c in enumerate(classes)})
    hf_config = AutoConfig.from_pretrained(hf_config_dir)          # local folder exported from Colab
    return AutoModelForSequenceClassification.from_config(hf_config)
