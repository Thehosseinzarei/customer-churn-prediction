"""Deterministic synthetic customer dataset for churn modelling.

Each customer is described by behavioural features a financial-services
team would plausibly have in a reporting warehouse. The churn label is
sampled from a known latent logit, so the signal is real but noisy:
inactivity, support tickets and failed payments raise churn risk, while
tenure, spend and product holdings lower it. Because the generating
process is documented here, the recovered model coefficients can be
sanity-checked against it.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


FEATURES = [
    "tenure_months",
    "monthly_spend_eur",
    "transactions_per_month",
    "days_since_last_transaction",
    "support_tickets_6m",
    "failed_payment_rate",
    "products_held",
]


@dataclass
class Customer:
    customer_id: int
    tenure_months: float
    monthly_spend_eur: float
    transactions_per_month: float
    days_since_last_transaction: float
    support_tickets_6m: float
    failed_payment_rate: float
    products_held: float
    churned: int

    def feature_vector(self) -> list[float]:
        return [getattr(self, name) for name in FEATURES]


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


def generate_customers(n: int = 6000, seed: int = 42) -> list[Customer]:
    """Generate ``n`` customers. Same seed -> identical dataset."""
    if n <= 0:
        raise ValueError("n must be positive")
    rng = random.Random(seed)
    customers: list[Customer] = []
    for cid in range(1, n + 1):
        tenure = round(rng.expovariate(1 / 30.0) + 1, 1)          # months, long tail
        spend = round(max(5.0, rng.gauss(180, 110)), 2)            # EUR / month
        txns = round(max(0.0, rng.gauss(spend / 22.0, 3.0)), 2)   # correlated with spend
        inactive = round(rng.expovariate(1 / 18.0), 1)             # days
        tickets = float(min(12, int(rng.expovariate(1 / 1.4))))    # last 6 months
        failed = round(min(0.9, abs(rng.gauss(0.03, 0.05))), 4)   # share of payments
        products = float(rng.choices([1, 2, 3, 4, 5],
                                      weights=[35, 30, 20, 10, 5])[0])

        # Latent churn logit (the ground truth the model should recover).
        logit = (
            -1.15
            - 0.032 * tenure
            - 0.0024 * spend
            - 0.07 * txns
            + 0.04 * inactive
            + 0.5 * tickets
            + 5.0 * failed
            - 0.55 * products
        )
        churned = 1 if rng.random() < _sigmoid(logit) else 0
        customers.append(Customer(cid, tenure, spend, txns, inactive,
                                  tickets, failed, products, churned))
    return customers
