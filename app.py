"""Flask routes only. All model code lives in src/: inference.py loads the exported model once and predicts on CPU."""
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")          # the app must never need the internet at run time
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from flask import Flask, jsonify, render_template, request  # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from inference import Predictor  # noqa: E402

MAX_CHARS = 5000                                      # longer input is rejected with a message
EXAMPLES = [
    "Manchester City extended their lead at the top of the table with a 3-0 win at Villa Park on Sunday.",
    "Shares in the carmaker fell 8% after it cut its profit forecast for the year, blaming weaker demand.",
    "Scientists have built a battery that charges in five minutes using a new silicon anode design.",
]

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024          # oversized requests get a 413 message, not a crash
predictor = Predictor(ROOT / "model", device="cpu")   # loaded once, at start-up


def check_input(text):
    """Return an error message for unusable input, or None if the text can be classified."""
    if text is not None and len(text) > MAX_CHARS:
        return f"Please keep the text under {MAX_CHARS:,} characters (yours has {len(text):,})."
    ok, message = predictor.preprocess.validate(text)
    return None if ok else message


@app.route("/", methods=["GET", "POST"])
def index():
    text, result, error = "", None, None
    if request.method == "POST":
        text = request.form.get("text", "")
        error = check_input(text)
        if error is None:
            result = predictor.predict(text)
    return render_template("index.html", text=text, result=result, error=error,
                           classes=predictor.classes, examples=EXAMPLES,
                           low_confidence=predictor.config.get("low_confidence", 0.6))


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True) or {}
    text = payload.get("text")
    if not isinstance(text, str):
        return jsonify(error='Send JSON like {"text": "your headline"}.'), 400
    error = check_input(text)
    if error:
        return jsonify(error=error), 400
    return jsonify(predictor.predict(text))


@app.route("/health")
def health():
    return jsonify(status="ok", model=predictor.config.get("model_name"), classes=predictor.classes)


@app.errorhandler(413)
def too_large(_):
    return render_template("index.html", text="", result=None, error="That input is too large. Please paste a headline or a short article.",
                           classes=predictor.classes, examples=EXAMPLES, low_confidence=0.6), 413


@app.errorhandler(500)
def server_error(_):
    return render_template("index.html", text="", result=None, error="Something went wrong on our side. Please try again.",
                           classes=predictor.classes, examples=EXAMPLES, low_confidence=0.6), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"News topic classifier running at http://127.0.0.1:{port}  (Ctrl+C to stop)")
    app.run(host="127.0.0.1", port=port, debug=False)
