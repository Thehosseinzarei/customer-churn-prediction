"""Train and evaluate a customer churn model; write output/report.json.

Usage:
    python main.py                  # 6,000 customers, seed 42
    python main.py --customers 20000 --seed 7
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from generate_data import FEATURES, generate_customers
from model import (LogisticRegression, StandardScaler, best_f1_threshold,
                   evaluate, stratified_split)


def run(n_customers: int = 6000, seed: int = 42) -> dict:
    started = time.perf_counter()
    customers = generate_customers(n_customers, seed)
    X = [c.feature_vector() for c in customers]
    y = [c.churned for c in customers]
    churn_rate = sum(y) / len(y)

    X_train, y_train, X_test, y_test = stratified_split(X, y, seed=seed)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = LogisticRegression(learning_rate=0.1, epochs=800, l2=0.01)
    model.fit(X_train_s, y_train)
    scores = model.predict_proba(X_test_s)
    metrics = evaluate(y_test, scores)
    best_t, best_f1 = best_f1_threshold(y_test, scores)
    metrics_at_best = evaluate(y_test, scores, best_t)

    # Coefficients are on standardised features, so magnitudes are
    # comparable: this is the "what drives churn?" ranking.
    drivers = sorted(
        ({"feature": name, "coefficient": round(w, 4)}
         for name, w in zip(FEATURES, model.weights_)),
        key=lambda d: abs(d["coefficient"]), reverse=True,
    )
    elapsed = time.perf_counter() - started
    report = {
        "customers": n_customers,
        "seed": seed,
        "churn_rate": round(churn_rate, 4),
        "train_size": len(X_train),
        "test_size": len(X_test),
        "test_metrics_at_0.5": metrics,
        "best_f1_threshold": best_t,
        "test_metrics_at_best_threshold": metrics_at_best,
        "churn_drivers_ranked": drivers,
        "final_train_log_loss": round(model.loss_history_[-1], 4),
        "elapsed_seconds": round(elapsed, 2),
    }

    print(f"Customers: {n_customers:,} | churn rate {churn_rate:.1%} | "
          f"train {len(X_train):,} / test {len(X_test):,}")
    print(f"Trained in {elapsed:.2f}s | final train log-loss "
          f"{model.loss_history_[-1]:.4f}")
    print(f"Test @0.50: AUC {metrics['roc_auc']:.3f} | accuracy "
          f"{metrics['accuracy']:.1%} | precision {metrics['precision']:.1%} | "
          f"recall {metrics['recall']:.1%} | F1 {metrics['f1']:.3f}")
    print(f"Best F1 threshold {best_t:.2f}: F1 {best_f1:.3f} | precision "
          f"{metrics_at_best['precision']:.1%} | recall "
          f"{metrics_at_best['recall']:.1%}")
    cm = metrics["confusion_matrix"]
    print(f"Confusion @0.50: TP {cm['tp']} FP {cm['fp']} TN {cm['tn']} FN {cm['fn']}")
    print("Churn drivers (standardised coefficient, + raises risk):")
    for d in drivers:
        print(f"  {d['feature']:<32} {d['coefficient']:+.3f}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--customers", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = run(args.customers, args.seed)
    out = Path(__file__).parent / "output" / "report.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Report written to {out}")
