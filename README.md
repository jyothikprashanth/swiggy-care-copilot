# Swiggy Care Copilot

## Overview

The Swiggy Care Copilot is one Python repository that predicts which food orders are likely to end in a refund
request, routes incoming care tickets to the right queue, and answers care-policy questions with the exact policy
that applies. It is built in six connected Parts; each later Part imports the code, data and models of the earlier
ones:

| Part | What it does | Main files |
|---|---|---|
| A | Data audit, cleaning, EDA and feature engineering | `src/data.py`, `src/eda.py`, `src/features.py`, `docs/data_audit.md`, `docs/eda_findings.md` |
| B | Customer segments and the refund-risk model (tuning, threshold, fairness, versioning) | `src/segments.py`, `src/train.py`, `src/predict.py`, `docs/modelling_report.md`, `models/model_registry.md` |
| C | Ticket text cleaning and two ticket classifiers | `src/text.py`, `docs/text_report.md` |
| D | Policy retrieval (RAG) with a deterministic mock LLM | `src/rag.py`, `src/llm.py`, `src/rag_eval.py`, `prompts/system_prompt.md`, `docs/rag_report.md` |
| E | Tool-using care agent with memory | `src/tools.py`, `src/memory.py`, `src/agent.py`, `src/agent_eval.py`, `docs/agent_report.md` |
| F | FastAPI service, batch vs real-time prediction, model card | `app.py`, `src/serve_log.py`, `docs/api_log.md`, this README |

All data is **synthetic**, produced by `src/generate_data.py` (the brief's generator, unchanged, seed 2604). It is
not Swiggy's real data and contains no real customer information. No paid service, API key or cloud account is
used; the "LLM" is the deterministic `mock_llm` in `src/llm.py`, and the API runs only on localhost.

## Setup

Python 3.11 or 3.12 is recommended (the pinned PyTorch 2.5.1 has no Windows build for Python 3.13); Python 3.10 also works. Create the virtual environment with that version, for example `py -3.11 -m venv .venv` on Windows.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1      macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m nltk.downloader wordnet      # optional: only used to print the stem-vs-lemma table in Part C
```

On macOS run `brew install libomp` before using XGBoost. The sentence-embedding model `all-MiniLM-L6-v2` is
downloaded once, free and without a key, from the public Hugging Face hub on first use and then cached.

## How to reproduce

Run these commands from the repository root, in this order. Each one regenerates the files listed next to it.

| # | command | regenerates |
|---|---|---|
| 1 | `python src/generate_data.py` | `data/raw/orders.csv`, `data/raw/tickets.csv`, `data/raw/policies.md` |
| 2 | `python -m src.data` | `data/processed/orders_clean.csv`, `docs/data_audit.md` |
| 3 | `python -m src.eda` | `docs/eda_findings.md` |
| 4 | `python -m src.features` | `data/processed/orders_features.csv` |
| 5 | `python -m src.segments` | `data/processed/orders_model.csv`, `data/processed/customer_segments.csv`, `models/segmenter.pkl` |
| 6 | `python -m src.train` | `docs/modelling_report.md`, `models/model_v1.pkl`, `models/model_v2.pkl`, `models/feature_columns.pkl`, `models/model_registry.md` (also re-runs step 5) |
| 7 | `python -m src.text` | `docs/text_report.md`, `models/ticket_tfidf_v1.pkl`, `models/ticket_mlp_v1.pt` |
| 8 | `python -m src.rag` | `data/processed/policy_store_sections.jsonl`, `data/processed/policy_store_fixed.jsonl` |
| 9 | `python -m src.rag_eval` | `docs/rag_report.md` |
| 10 | `python -m src.agent_eval` | `docs/agent_report.md` |
| 11 | `python -m src.serve_log` | `docs/api_log.md`, `data/processed/predictions_batch.csv` (starts and stops the API itself) |
| 12 | `python -m pytest -q` | runs the acceptance tests in `tests/` |

To run the API yourself:

```bash
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

then open `/docs` on that address. Endpoints: `GET /health`, `POST /predict-risk`, `POST /triage`, `POST /ask`.

Test output of step 12 on the committed state:

```text
.............                                                            [100%]
13 passed
```

## Repository layout

```text
<repo>/
├── README.md
├── requirements.txt
├── app.py                         # Part F: FastAPI service
├── data/
│   ├── raw/                       # orders.csv, tickets.csv, policies.md (never edited)
│   └── processed/                 # all derived files (clean orders, features, segments, policy stores, predictions)
├── notebooks/                     # optional exploration, not graded (empty)
├── src/
│   ├── generate_data.py           # the brief's generator, unchanged
│   ├── data.py                    # Part A: read, audit, clean
│   ├── eda.py                     # Part A: EDA report (added file)
│   ├── features.py                # Part A: build_features
│   ├── segments.py                # Part B: K-Means segments
│   ├── train.py                   # Part B: training, tuning, threshold, fairness, versioning
│   ├── predict.py                 # Parts B and F: load_model, predict_one, predict_batch, RISK_THRESHOLD
│   ├── text.py                    # Part C: clean_text, preprocess, tfidf_manual, classifiers, classify_ticket
│   ├── rag.py                     # Part D: chunkers, cosine_sim, store, retrieve, keyword baseline
│   ├── llm.py                     # Part D: build_prompt, mock_llm, answer, MIN_SCORE
│   ├── rag_eval.py                # Part D: evaluation report (added file)
│   ├── tools.py                   # Part E: four tools
│   ├── memory.py                  # Part E: Memory class
│   ├── agent.py                   # Part E: run_agent
│   ├── agent_eval.py              # Part E: session and scenario report (added file)
│   └── serve_log.py               # Part F: request log and timing report (added file)
├── models/                        # segmenter.pkl, model_v1.pkl, model_v2.pkl, ticket models, model_registry.md
├── prompts/
│   └── system_prompt.md           # Part D: static prompt sections
├── tests/
│   └── test_acceptance.py         # acceptance checks for Parts A to F
└── docs/
    ├── data_audit.md              # Part A
    ├── eda_findings.md            # Part A
    ├── modelling_report.md        # Part B
    ├── text_report.md             # Part C
    ├── rag_report.md              # Part D
    ├── agent_report.md            # Part E
    └── api_log.md                 # Part F
```

## Versions used

| item | version |
|---|---|
| Python | 3.13.18 |
| NumPy | 2.1.3 |
| pandas | 2.2.3 |
| scikit-learn | 1.5.2 |
| XGBoost | 2.1.3 |
| PyTorch (CPU) | 2.5.1 |
| sentence-transformers | 3.3.1 |
| FastAPI | 0.115.6 |

Also tested on Windows 11 with Python 3.11: `pip install -r requirements.txt` and `python -m pytest -q` (13 passed).

All other packages are pinned in `requirements.txt`. With these versions the generator output matches the brief's
reference run exactly: 4,080 rows x 21 columns, 80 exact duplicates, 4,000 unique orders, 1,048 customers, 169 / 195
missing `restaurant_rating` / `customer_age` (165 / 189 after removing duplicates), 427 refunds (10.675 percent),
900 tickets (150 per category) and 12 policies.

## Results summary

All numbers are copied from the reports in `docs/`.

**Part B, refund-risk champion (`models/model_v2.pkl`, tuned XGBoost) on the 800-order test set**
(`docs/modelling_report.md`):

| metric | value |
|---|---|
| ROC AUC | 0.7817 |
| cross-validated average precision (tuning metric) | 0.4082 |
| at `RISK_THRESHOLD = 0.2`: precision / recall / F1 | 0.3514 / 0.4588 / 0.3980 |
| test-set cost at 0.2 (FP INR 15, FN INR 120) | INR 6,600 (vs INR 8,055 at threshold 0.5) |
| always-"no refund" accuracy (baseline) | 0.8938 |

**Part C, ticket classifiers on the 180-ticket test set** (`docs/text_report.md`):

| classifier | macro-F1 |
|---|---|
| TF-IDF + logistic regression | 0.9554 |
| Sentence embeddings + PyTorch MLP (used for routing) | 0.9778 |

**Part D, policy retrieval on 12 labelled questions** (`docs/rag_report.md`):

| method | hit@1 | hit@3 |
|---|---|---|
| Semantic, section chunks | 10 / 12 (83.3%) | 11 / 12 (91.7%) |
| Semantic, 200-character chunks | 10 / 12 (83.3%) | 11 / 12 (91.7%) |
| Keyword baseline | 5 / 12 (41.7%) | 6 / 12 (50.0%) |

With `MIN_SCORE = 0.20`, all 3 out-of-scope questions are refused and 0 of 12 in-scope questions are wrongly refused.
**Part E:** 8 / 8 agent scenarios match their expected delay, INR amount and tool calls (`docs/agent_report.md`).

## Model card

**Model:** `models/model_v2.pkl`, an XGBoost classifier (200 trees, depth 2, learning rate 0.05) that predicts
`refund_requested` for a delivered order, used with `RISK_THRESHOLD = 0.2`. Baseline `models/model_v1.pkl` is a
logistic regression. Ticket routing uses `models/ticket_mlp_v1.pt`; policy answers use retrieval plus `mock_llm`.

**Intended use:** rank orders for a *proactive* check by the care team (for example a nightly list of orders to look
at before the customer complains) and route tickets to the right queue. It is a decision-support tool. It must not
reject, approve or deny a refund on its own.

**Data:** synthetic orders, tickets and policies from `src/generate_data.py` (seed 2604): 4,000 unique orders from
1,048 customers in 10 Indian cities, January to June 2026, refund rate 10.675 percent. Because the data is synthetic,
the model has never seen real customer behaviour; its numbers say how well it recovers the generator's rules, not
how it would perform on Swiggy's real orders.

**Metrics:** see Results summary. At threshold 0.2 the model flags 111 of 800 test orders and catches 39 of the 85
refunds (recall 0.4588) with precision 0.3514.

**Fairness findings (Part B task 8):** on the test set, Tier-2 orders are flagged more often than Metro orders
(share predicted risky 0.2048 vs 0.1215, gap 0.0834), recall is 0.5000 vs 0.4478 (gap 0.0522) and precision 0.2647 vs
0.3896 (gap 0.1249). Tier-2 really does have more delays and a higher refund rate (13.10 vs 10.05 percent), so a
higher flag rate is expected; the precision gap means Tier-2 customers receive more unnecessary checks. Tier-2 has
only 18 positive test orders, so these gaps are indicative only.

**Known limitations:**
- Synthetic data; real-world performance is unknown.
- The model uses `actual_delivery_min` and `delay_min`, so it can only score an order after delivery.
- Moderate ranking power (ROC AUC 0.78): more than half of the flagged orders are not refunded.
- 0.2 is the lowest threshold in the cost table and is chosen on the test set, so the reported cost is slightly
  optimistic, and an even lower threshold might be cheaper.
- Cleaning medians, IQR fences and segments are computed on all 4,000 rows (a known simplification).
- Retrieval misses two of the twelve evaluation questions (Q1 and Q12 in `docs/rag_report.md`), and `mock_llm` only
  copies sentences from the top chunk, so a wrong top chunk gives a wrong (but cited) answer.

**Human-oversight rule:** a flagged order only triggers a *check* by a care executive; any refund rejection, any
compensation beyond policy P01 and any account change must be decided by a person. As policy P12 says, orders
flagged as high refund risk are reviewed by a human before any automatic rejection. The agent refuses rather than
guesses when no policy applies, and escalations go to a senior care executive.

## Monitoring and retraining

| signal | how it is measured | trigger that starts retraining or review |
|---|---|---|
| Refund rate | weekly share of orders with `refund_requested = 1` | outside 8 to 13.5 percent (training rate 10.675 percent) for two weeks in a row |
| Delivery-delay distribution | weekly median and 90th percentile of `delay_min`; population stability index (PSI) against the training data | PSI above 0.2, or the median delay moves by more than 5 minutes |
| Ticket category mix and routing confidence | weekly share of each of the six categories; median `classify_ticket` confidence | any category share moves by more than 10 percentage points from about 16.7 percent, or median confidence falls below 0.7 |
| Model quality on labelled orders | monthly ROC AUC and recall at `RISK_THRESHOLD` on orders whose refund outcome is known | ROC AUC below 0.72 or recall below 0.35 |
| Fairness | monthly flag rate, recall and precision for Metro vs Tier-2 | any absolute gap above 0.15 |
| Policy handbook | any edit to `policies.md` | rebuild the policy stores (`python -m src.rag`) and re-run `python -m src.rag_eval` before release |

When a trigger fires: re-run steps 2 to 7 of "How to reproduce" on the new data, compare the new model with the
current `model_v2.pkl` by cross-validated score, and register the winner as a new version.

## Versioning

**Under Git:** all code (`src/`, `app.py`, `tests/`), the prompt (`prompts/system_prompt.md`), the reports
(`docs/`), `requirements.txt`, the model registry (`models/model_registry.md`) and, for this assignment, the small
data and model files themselves so that graders can check them.

**Under a data-and-model version control tool such as DVC (in a real project):** `data/raw/`, `data/processed/`
(including the policy vector stores), and the binary model files `models/*.pkl` and `models/*.pt`. Git would then
hold only small pointer files with their hashes, so each commit names the exact data and model versions it used
without storing large binaries in Git history.

**Why code alone cannot reproduce a model:** the trained weights depend on the exact data version (a regenerated
or updated CSV gives different rows), the library versions (NumPy, scikit-learn, XGBoost and PyTorch can change
random-number streams and algorithms), the random seeds and the search results of the tuning step. The same
`train.py` run on another data version or library version produces a different model, which is why each model
version is recorded with its training data file and metrics in `models/model_registry.md`.

## Responsible AI checklist

| # | item | status | where it is shown |
|---|---|---|---|
| 1 | Data representativeness | met (with limitation) | `docs/data_audit.md` and the Model card "Data" paragraph: the data is synthetic; city, tier, payment and weather mixes are reported in `docs/eda_findings.md` (d); real-world representativeness is a stated limitation |
| 2 | Missing data and outliers handled | met | `docs/data_audit.md` "Cleaning choices": duplicates removed, medians for rating and age, 410 IQR outliers flagged with `is_high_value_order` instead of deleted |
| 3 | Bias evaluated on all groups | met | `docs/modelling_report.md` section 8 (Metro and Tier-2: parity, recall, precision, sample sizes) and Model card "Fairness findings" |
| 4 | Stability under cross-validation | met | `docs/modelling_report.md` sections 4 and 5: 5-fold stratified CV mean and standard deviation for every model; overfitting gaps stated |
| 5 | Explainability | met | `docs/modelling_report.md` section 7 (L1/L2 coefficients, impurity and permutation importance); every agent answer cites its policy ID and returns a full trace (`docs/agent_report.md`) |
| 6 | Privacy | met | synthetic data only, no real customer information; the prompt forbids asking for OTPs, passwords, UPI PINs or card numbers (`prompts/system_prompt.md`); no keys or secrets in the repository |
| 7 | Human oversight for high-risk decisions | met | Model card "Human-oversight rule": flags only trigger human checks; refund decisions stay with a person |
| 8 | Continuous monitoring | met (planned) | "Monitoring and retraining" section: six signals with concrete triggers; it is a plan, not a running system, because the project runs only on localhost |
