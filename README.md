# News topic classifier (semi-supervised DistilBERT)

Paste a news headline or short article and get its topic (**World, Sports, Business or Sci/Tech**) with a confidence score.
The model was trained with only **1,200 labelled articles (1% of AG News)**, plus confidence-thresholded pseudo-labels on the unlabelled rest.
**Educational prototype**: it learned from 2004–05 news, so modern topics may be misjudged. Don't use it for real decisions.

## Setup and run (macOS / Linux; tested on a MacBook Air M1, CPU only)
```bash
git clone <https://github.com/prasadgvvnl-dotcom/Semi-supervised-Text-Classification-with-Pseudo-Labels> && cd news-topic-classifier
python3.12 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# download best_model.pth  from the below url 
"https://drive.google.com/file/d/1ITG_q1qu064qrvCHB77TZegDTfN4s3lv/view?usp=drive_link " 

python app.py                          # open http://127.0.0.1:5000
```
Run the tests and regenerate the testing evidence:
```bash
pytest -q                              # parity check, smoke test, app tests
python tests/collect_evidence.py       # writes evidence/evidence.md
```
The app runs on CPU and needs no internet once installed: the tokenizer, model architecture and weights are all loaded from `model/`.

## How it is organised
| Path | Contents |
|---|---|
| `app.py` | Flask routes only (`/`, `/api/predict`, `/health`) and input checks |
| `src/preprocessing.py` | The same text cleaning used in training |
| `src/model.py` | Builds DistilBERT from `model/hf_config/` (offline) |
| `src/inference.py` | Loads the exported model once; `predict()` returns label, confidence and all four probabilities |
| `model/` | `config.json`, `classes.json`, `tokenizer/`, `hf_config/`, and `best_model.pth` (downloaded; not in git) |
| `templates/`, `static/` | The web interface |
| `tests/` | Parity check, smoke test, app tests, evidence script |
| `notebook/training.ipynb` | Training notebook (Google Colab, T4 GPU) |

## Model and data
- **Model:** `distilbert-base-uncased` fine-tuned with self-training: confidence-thresholded, class-balanced pseudo-labels over several rounds. Settings are in `model/config.json`.
- **Data:** AG News (Zhang et al., 2015) via Hugging Face `fancyzhx/ag_news`: 120,000 training and 7,600 test articles. The licence is listed as *unknown*; the source states it may be used for research and non-commercial purposes. The data is **not** in this repository; the notebook downloads it.



## Known limitations
- Trained on 2004–05 news: modern topics (crypto, AI, social media) are out of domain and can be misclassified. See `evidence/evidence.md`.
- Business and Sci/Tech overlap and are the most common confusion.
- Validation scores are slightly optimistic, because the same set was used for model selection.
- Low-confidence predictions (below 60%) are flagged in the interface.

## Credits
Hugging Face `transformers` and `datasets`; DistilBERT (Sanh et al., 2019); AG News (Zhang et al., 2015); Flask.
The training loop follows the standard PyTorch / Hugging Face fine-tuning pattern, adapted.

## AI- Declaration 
Generative AI tools, were used in some part of the development for assistance, entire application folder were manually executed and verified by me. 


