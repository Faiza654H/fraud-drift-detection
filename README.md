# Fraud Detection with Concept Drift Analysis

**Studying how machine learning models degrade over time, and how to fix it.**

Fraud detection models are trained on the past, but fraudsters change tactics and customer behaviour shifts.
This is **concept drift**, and it silently erodes a model's accuracy after deployment. This project:

1. builds a strong fraud classifier on the IEEE-CIS transaction data (≈590K transactions over ≈6 months);
2. **replays history month by month** to measure how fast a model trained once ("static") decays;
3. diagnoses *why*, using feature drift (PSI), label drift, and adversarial validation;
4. compares **model-update policies** (never retrain, periodic, sliding window, drift-triggered, performance-triggered)
   on accuracy versus compute cost.

> The question it answers: *"How long can we trust a fraud model, and when should we retrain it?"*

## Why the evaluation is done this way

| Design choice | Reason |
|---|---|
| **Time-based splits**, never random | A random split leaks the future into training and hides decay. |
| **PR-AUC, recall at a 1% alert budget, amount-weighted recall** | Only about 3.5% of rows are fraud, so accuracy is meaningless. Analysts can only review a small share of transactions. |
| **Frozen alert threshold** | A deployed system uses a fixed cut-off. We track how the share of flagged transactions drifts. |
| **Causal replay with optional label delay** | The model for window *t* only sees data that ended before *t* (real fraud labels arrive late). A test asserts this. |
| **No time column as a feature** | `TransactionDT` is excluded, so the model cannot memorise "when". |
| **Drop mostly-missing columns using early data only** | No information from the future decides which features to keep. |

Details and limitations: [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1) Verify everything works on synthetic data (about 30 seconds). These results are NOT findings.
python make_synthetic.py
python run_pipeline.py --data-dir data/synthetic --out-dir results_synthetic --fast --skip-shap

# 2) Download the real data (Kaggle: "IEEE-CIS Fraud Detection") into data/raw/
#    needs: train_transaction.csv (and optionally train_identity.csv)
#    kaggle competitions download -c ieee-fraud-detection -f train_transaction.csv -p data/raw
python run_pipeline.py --data-dir data/raw --sample-frac 0.4 --fast        # laptop-friendly first run
python run_pipeline.py --data-dir data/raw                                  # full run (more RAM and time)

pytest -q                                                                    # unit tests
```

Outputs land in `results/` (CSV tables, `SUMMARY.md`, and PNG figures in `results/figures/`).

## Repository layout

```
fraud_drift/           data.py  features.py  models.py  metrics.py  drift.py  policies.py  explain.py  plots.py
run_pipeline.py        end-to-end experiment (CLI)
make_synthetic.py      synthetic data with built-in drift, used only for testing the pipeline
tests/test_core.py     PSI, metrics, leakage guard, end-to-end smoke test
docs/                  METHODOLOGY.md  LEARNING_GUIDE.md  INTERVIEW_PREP.md
```

## Results

> **Fill this section in from your own run.** Open `results/SUMMARY.md` and `results/figures/`, then replace this
> block with the real numbers and 3–5 sentences describing what you observed (see `docs/LEARNING_GUIDE.md`, Step 7).
> Do not copy numbers from anywhere else, and do not report anything from the synthetic data.

## Limitations and future work

* Windows are 30 days and only about 4 evaluation windows exist, so conclusions come with wide uncertainty. Repeating with several seeds and window sizes would quantify this.
* Categorical text is turned into integer codes (compact but crude). Target or frequency encoding is a natural improvement.
* Hyper-parameters are fixed, not tuned per window.
* Real-time delays in labels are modelled with a simple window lag (`--label-delay`).
* Extensions: drift-aware sample weighting, ensembles of old and new models, online learning, cost-sensitive thresholds.

## Acknowledgements

Dataset: IEEE-CIS Fraud Detection (Kaggle). Code scaffolding was developed with the help of an AI assistant (Claude);
the experiments, analysis and conclusions are the author's own, drawn from running the pipeline.
