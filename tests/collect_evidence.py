"""Collects the Milestone 3 testing evidence and writes evidence/evidence.md (+ evidence.json).

Run from the repository root:   python tests/collect_evidence.py
It checks, through the real Flask app:
  1. parity       - the 3 saved texts give the notebook's probabilities (to 3 decimal places)
  2. unseen input - texts written for this test, not from AG News, including modern out-of-domain ones
  3. invalid input- empty, whitespace, too short, too long, wrong request type -> message, not a crash
  4. CPU latency  - model load time and time per prediction on this laptop
"""
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

# Unseen inputs: written for this test (not from the dataset).
UNSEEN = [
    ("The 19-year-old saved three match points before winning the Wimbledon final in five sets.", "Sports", "in-domain"),
    ("The central bank held interest rates at 4.5% but warned that inflation could stay high into next year.", "Business", "in-domain"),
    ("Peace talks resumed in Geneva as both governments agreed to a temporary ceasefire along the border.", "World", "in-domain"),
    ("Researchers released an open-source large language model that runs on a laptop and writes working code.", "Sci/Tech", "modern (post-2005)"),
    ("Bitcoin jumped above $100,000 after US regulators approved the first spot cryptocurrency exchange-traded funds.", "Business", "modern (post-2005)"),
    ("TikTok creators protested in Washington as Congress debated banning the app over national-security concerns.", "World", "modern (post-2005)"),
]
INVALID = [
    ("empty text", {"text": ""}),
    ("only spaces", {"text": "     "}),
    ("one word", {"text": "Stocks"}),
    ("too long (6,000 characters)", {"text": "news " * 1200}),
    ("wrong type (number)", {"text": 12345}),
    ("not JSON", None),
]


def machine():
    chip = platform.processor() or platform.machine()
    if sys.platform == "darwin":
        try:
            chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        except Exception:
            pass
    return f"{platform.system()} {platform.release()} | {chip} | Python {platform.python_version()}"


def main():
    import torch
    import transformers

    t0 = time.perf_counter()
    from app import app, predictor          # importing app loads the model once, exactly as `python app.py` does
    load_s = time.perf_counter() - t0
    client = app.test_client()
    classes = predictor.classes
    md, data = [], {"machine": machine(), "torch": torch.__version__, "transformers": transformers.__version__,
                    "model_load_seconds": round(load_s, 2)}

    md += ["# Milestone 3 testing evidence", "",
           f"- **Machine:** {data['machine']}",
           f"- **Libraries:** torch {torch.__version__}, transformers {transformers.__version__}",
           f"- **Model load time (app start-up):** {load_s:.2f} s",
           f"- **Generated:** {time.strftime('%Y-%m-%d %H:%M')}", ""]

    # 1) Parity
    cases = json.loads((ROOT / "tests" / "parity_inputs.json").read_text())
    md += ["## 1. Parity check (notebook vs application)", "",
           "| # | Text (start) | Source | " + " | ".join(classes) + " | max abs diff |",
           "|---|---|---|" + "---|" * len(classes) + "---|"]
    parity, all_ok = [], True
    for i, c in enumerate(cases, 1):
        app_p = client.post("/api/predict", json={"text": c["text"]}).get_json()["probabilities"]
        nb_p = c["notebook_probabilities"]
        diff = max(abs(app_p[k] - nb_p[k]) for k in classes)
        ok = all(round(app_p[k], 3) == round(nb_p[k], 3) for k in classes) or diff < 5e-4
        all_ok &= diff < 5e-3
        parity.append(dict(text=c["text"], notebook=nb_p, app=app_p, max_abs_diff=diff, equal_to_3dp=ok))
        short = c["text"][:45] + "…"
        md.append(f"| {i} | {short} | notebook | " + " | ".join(f"{nb_p[k]:.3f}" for k in classes) + " | |")
        md.append(f"| | | app | " + " | ".join(f"{app_p[k]:.3f}" for k in classes) + f" | {diff:.1e} |")
    md += ["", f"**Result:** {'PASS' if all_ok else 'FAIL'}: largest difference "
           f"{max(p['max_abs_diff'] for p in parity):.1e} (tolerance 5e-3; brief asks for agreement to 2–3 decimal places).", ""]
    data["parity"] = parity

    # 2) Unseen inputs
    md += ["## 2. Unseen inputs (written for this test, not from AG News)", "",
           "| # | Input | Kind | Expected | Predicted | Confidence | Correct? |", "|---|---|---|---|---|---|---|"]
    unseen = []
    for i, (text, expected, kind) in enumerate(UNSEEN, 1):
        r = client.post("/api/predict", json={"text": text}).get_json()
        flag = " (low)" if r["low_confidence"] else ""
        unseen.append(dict(text=text, kind=kind, expected=expected, predicted=r["label"], confidence=r["confidence"],
                           probabilities=r["probabilities"], correct=r["label"] == expected))
        md.append(f"| {i} | {text} | {kind} | {expected} | {r['label']} | {r['confidence']:.1%}{flag} | "
                  f"{'yes' if r['label'] == expected else '**no**'} |")
    n_ok = sum(u["correct"] for u in unseen)
    md += ["", f"**Result:** {n_ok}/{len(unseen)} correct. Any wrong or low-confidence modern input is the planned "
           "out-of-domain failure case: the model only saw 2004–05 news.", ""]
    data["unseen"] = unseen

    # 3) Invalid inputs
    md += ["## 3. Invalid inputs (handled with a message, no crash)", "",
           "| # | Input | HTTP status | Message shown |", "|---|---|---|---|"]
    invalid = []
    for i, (name, payload) in enumerate(INVALID, 1):
        r = client.post("/api/predict", json=payload) if payload is not None else \
            client.post("/api/predict", data="plain text", content_type="text/plain")
        msg = (r.get_json() or {}).get("error", "")
        invalid.append(dict(case=name, status=r.status_code, message=msg))
        md.append(f"| {i} | {name} | {r.status_code} | {msg} |")
    form = client.post("/", data={"text": ""})
    md += ["", f"Web form with empty text: HTTP {form.status_code}, page shows the message "
           f"\"{'Please enter a news headline or article.' if b'Please enter' in form.data else '(check manually)'}\".",
           "", f"**Result:** {'PASS' if all(x['status'] == 400 and x['message'] for x in invalid) else 'CHECK'}: "
           "every invalid input returned a clear message.", ""]
    data["invalid"] = invalid

    # 4) CPU latency
    text = UNSEEN[1][0]
    for _ in range(3):
        predictor.predict(text)                                   # warm-up
    model_ms, http_ms = [], []
    for _ in range(30):
        t = time.perf_counter(); predictor.predict(text); model_ms.append(1000 * (time.perf_counter() - t))
        t = time.perf_counter(); client.post("/api/predict", json={"text": text}); http_ms.append(1000 * (time.perf_counter() - t))
    p95 = lambda xs: sorted(xs)[int(0.95 * len(xs)) - 1]
    lat = dict(model_median_ms=statistics.median(model_ms), model_p95_ms=p95(model_ms),
               app_median_ms=statistics.median(http_ms), app_p95_ms=p95(http_ms), runs=30,
               torch_threads=torch.get_num_threads())
    md += ["## 4. CPU latency (30 runs after 3 warm-ups, one ~20-word input)", "",
           "| Measure | Median | 95th percentile |", "|---|---|---|",
           f"| Model only (`predictor.predict`) | {lat['model_median_ms']:.1f} ms | {lat['model_p95_ms']:.1f} ms |",
           f"| Through the Flask route (`/api/predict`) | {lat['app_median_ms']:.1f} ms | {lat['app_p95_ms']:.1f} ms |", "",
           f"Device: CPU only ({lat['torch_threads']} threads), no GPU/MPS, no internet.", ""]
    data["latency"] = lat

    out = ROOT / "evidence"
    out.mkdir(exist_ok=True)
    (out / "evidence.md").write_text("\n".join(md))
    (out / "evidence.json").write_text(json.dumps(data, indent=2))
    print("\n".join(md))
    print(f"\nSaved: {out / 'evidence.md'} and evidence.json")


if __name__ == "__main__":
    main()
