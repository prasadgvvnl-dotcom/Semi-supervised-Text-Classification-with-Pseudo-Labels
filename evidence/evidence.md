# Milestone 3 testing evidence

- **Machine:** Darwin 24.5.0 | Apple M1 | Python 3.12.0
- **Libraries:** torch 2.14.1, transformers 5.22.1
- **Model load time (app start-up):** 2.34 s
- **Generated:** 2026-12-05 04:22

## 1. Parity check (notebook vs application)

| # | Text (start) | Source | World | Sports | Business | Sci/Tech | max abs diff |
|---|---|---|---|---|---|---|---|
| 1 | Manchester United came from behind to beat Ar… | notebook | 0.000 | 0.999 | 0.000 | 0.000 | |
| | | app | 0.000 | 0.999 | 0.000 | 0.000 | 3.0e-07 |
| 2 | Oil prices climbed to a three-month high afte… | notebook | 0.000 | 0.000 | 0.999 | 0.000 | |
| | | app | 0.000 | 0.000 | 0.999 | 0.000 | 1.1e-06 |
| 3 | Researchers unveiled a new chip design that c… | notebook | 0.000 | 0.000 | 0.000 | 0.999 | |
| | | app | 0.000 | 0.000 | 0.000 | 0.999 | 7.2e-07 |

**Result:** PASS: largest difference 1.1e-06 (tolerance 5e-3; brief asks for agreement to 2–3 decimal places).

## 2. Unseen inputs (written for this test, not from AG News)

| # | Input | Kind | Expected | Predicted | Confidence | Correct? |
|---|---|---|---|---|---|---|
| 1 | The 19-year-old saved three match points before winning the Wimbledon final in five sets. | in-domain | Sports | Sports | 99.9% | yes |
| 2 | The central bank held interest rates at 4.5% but warned that inflation could stay high into next year. | in-domain | Business | Business | 99.9% | yes |
| 3 | Peace talks resumed in Geneva as both governments agreed to a temporary ceasefire along the border. | in-domain | World | World | 99.9% | yes |
| 4 | Researchers released an open-source large language model that runs on a laptop and writes working code. | modern (post-2005) | Sci/Tech | Sci/Tech | 99.9% | yes |
| 5 | Bitcoin jumped above $100,000 after US regulators approved the first spot cryptocurrency exchange-traded funds. | modern (post-2005) | Business | Business | 99.8% | yes |
| 6 | TikTok creators protested in Washington as Congress debated banning the app over national-security concerns. | modern (post-2005) | World | Sci/Tech | 99.9% | **no** |

**Result:** 5/6 correct. Any wrong or low-confidence modern input is the planned out-of-domain failure case: the model only saw 2004–05 news.

## 3. Invalid inputs (handled with a message, no crash)

| # | Input | HTTP status | Message shown |
|---|---|---|---|
| 1 | empty text | 400 | Please enter a news headline or article. |
| 2 | only spaces | 400 | Please enter a news headline or article. |
| 3 | one word | 400 | Please enter at least 3 words so the topic can be judged. |
| 4 | too long (6,000 characters) | 400 | Please keep the text under 5,000 characters (yours has 6,000). |
| 5 | wrong type (number) | 400 | Send JSON like {"text": "your headline"}. |
| 6 | not JSON | 400 | Send JSON like {"text": "your headline"}. |

Web form with empty text: HTTP 200, page shows the message "Please enter a news headline or article.".

**Result:** PASS: every invalid input returned a clear message.

## 4. CPU latency (30 runs after 3 warm-ups, one ~20-word input)

| Measure | Median | 95th percentile |
|---|---|---|
| Model only (`predictor.predict`) | 17.5 ms | 18.0 ms |
| Through the Flask route (`/api/predict`) | 18.0 ms | 18.3 ms |

Device: CPU only (4 threads), no GPU/MPS, no internet.
