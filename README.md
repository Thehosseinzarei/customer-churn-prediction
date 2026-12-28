# Customer Churn Prediction

Predicting which financial-services customers are likely to churn, with
**logistic regression implemented from scratch** in the Python standard
library — no scikit-learn, no pip installs. Every step (standardisation,
gradient descent, L2 regularisation, ROC-AUC) is written out and unit
tested, so the model can be explained end to end.

**Author:** Hossein Zarei Karyani — Big Data, Python Automation & SQL Reporting
**Portfolio:** https://thehosseinzarei.github.io/

## Quick start

```bash
python main.py                        # 6,000 customers, seed 42
python main.py --customers 20000 --seed 7
python -m unittest discover -s tests -v
```

Requires Python 3.10+. No third-party dependencies (`requirements.txt`
documents that). Results are written to `output/report.json`.

## How it works

1. **Data** (`generate_data.py`) — a deterministic synthetic dataset of
   6,000 customers with seven behavioural features: tenure, monthly
   spend, transactions per month, days since last transaction, support
   tickets, failed-payment rate and products held. Labels are sampled
   from a documented latent logit, so the true drivers are known and the
   recovered coefficients can be checked against them.
2. **Split** — stratified 75/25 train/test split, so the churn rate is
   the same on both sides.
3. **Scaling** — z-score standardisation fitted on the training set
   only (fitting on all data would leak test information).
4. **Model** (`model.py`) — full-batch gradient descent, 800 epochs,
   learning rate 0.1, L2 penalty 0.01 (not applied to the bias).
5. **Evaluation** — accuracy, precision, recall, F1, log-loss and
   ROC-AUC (rank/Mann-Whitney form, ties handled), plus a threshold
   scan, because the default 0.5 threshold suits imbalanced churn badly.

## Real run output

Run on 2026-12-28, deterministic (seed 42):

```
Customers: 6,000 | churn rate 10.7% | train 4,501 / test 1,499
Trained in 7.84s | final train log-loss 0.2646
Test @0.50: AUC 0.827 | accuracy 90.4% | precision 76.7% | recall 14.4% | F1 0.242
Best F1 threshold 0.20: F1 0.451 | precision 38.5% | recall 54.4%
Confusion @0.50: TP 23 FP 7 TN 1332 FN 137
Churn drivers (standardised coefficient, + raises risk):
  tenure_months                    -0.706
  days_since_last_transaction      +0.586
  support_tickets_6m               +0.510
  products_held                    -0.492
  transactions_per_month           -0.245
  monthly_spend_eur                -0.230
  failed_payment_rate              +0.106
```

## Reading the results

- **AUC 0.827** means a randomly chosen churner is ranked above a
  randomly chosen non-churner 82.7% of the time — solid ranking quality
  for seven features.
- **Accuracy alone misleads**: predicting "nobody churns" already scores
  89.3% at this churn rate. That is why precision/recall and AUC are
  reported alongside it.
- **Threshold is a business choice**: at 0.50 the model flags few
  customers but is right 76.7% of the time (good for an expensive
  retention offer); at 0.20 it catches 54.4% of churners at 38.5%
  precision (better for a cheap email campaign). The report includes
  both operating points.
- **Drivers match the generating process**: short tenure, inactivity
  and support tickets raise risk; holding more products lowers it. The
  sign check is enforced by a unit test.

## Tests

11 unit tests cover determinism, churn-rate plausibility, sigmoid
stability at extreme inputs, scaler centring, stratified-split rates,
AUC on perfect/reversed/tied scores, input validation (bad split
ratios, non-binary labels and length mismatches raise instead of
silently dropping rows), and an end-to-end check that the model learns
the signal (AUC > 0.75) with correctly signed coefficients.

## Project layout

```
generate_data.py   synthetic customers with a known churn process
model.py           scaler, logistic regression, metrics, threshold scan
main.py            train, evaluate, print report, write output/report.json
tests/             unit tests (unittest, standard library)
```

## Limitations & next steps

Synthetic data with a logistic ground truth flatters a logistic model;
on real data I would add time-based validation (train on earlier months,
test on later ones), calibration checks, and compare against gradient
boosting before trusting the scores for retention spend.

## License

MIT — see `LICENSE`.
