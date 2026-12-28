import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from generate_data import FEATURES, generate_customers
from model import (LogisticRegression, StandardScaler, evaluate, roc_auc,
                   sigmoid, stratified_split)


class TestData(unittest.TestCase):
    def test_deterministic_and_sized(self):
        a, b = generate_customers(200, 42), generate_customers(200, 42)
        self.assertEqual([c.churned for c in a], [c.churned for c in b])
        self.assertEqual(len(a[0].feature_vector()), len(FEATURES))

    def test_churn_rate_is_plausible(self):
        customers = generate_customers(6000, 42)
        rate = sum(c.churned for c in customers) / len(customers)
        self.assertTrue(0.05 < rate < 0.45, rate)

    def test_invalid_size(self):
        with self.assertRaises(ValueError):
            generate_customers(0)


class TestModelPieces(unittest.TestCase):
    def test_sigmoid_extremes_do_not_overflow(self):
        self.assertAlmostEqual(sigmoid(0), 0.5)
        self.assertAlmostEqual(sigmoid(1000), 1.0)
        self.assertAlmostEqual(sigmoid(-1000), 0.0)

    def test_scaler_centres_training_data(self):
        X = [[1.0, 10.0], [3.0, 20.0], [5.0, 30.0]]
        scaled = StandardScaler().fit_transform(X)
        for j in range(2):
            self.assertAlmostEqual(sum(r[j] for r in scaled) / 3, 0.0, places=9)

    def test_stratified_split_keeps_rate_and_sizes(self):
        X = [[float(i)] for i in range(1000)]
        y = [1] * 200 + [0] * 800
        _, y_train, _, y_test = stratified_split(X, y, 0.25, seed=1)
        self.assertEqual((len(y_train), len(y_test)), (750, 250))
        self.assertAlmostEqual(sum(y_test) / len(y_test), 0.2, places=9)

    def test_auc_perfect_and_reversed(self):
        y = [0, 0, 1, 1]
        self.assertEqual(roc_auc(y, [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertEqual(roc_auc(y, [0.9, 0.8, 0.2, 0.1]), 0.0)
        self.assertEqual(roc_auc(y, [0.5, 0.5, 0.5, 0.5]), 0.5)


class TestInputValidation(unittest.TestCase):
    """Bad inputs must raise, not silently drop or truncate rows."""

    def test_split_rejects_bad_ratio_labels_and_lengths(self):
        X, y = [[float(i)] for i in range(10)], [0, 1] * 5
        for ratio in (0, 1, 1.5, -0.1):
            with self.assertRaises(ValueError, msg=str(ratio)):
                stratified_split(X, y, ratio)
        with self.assertRaises(ValueError):
            stratified_split(X, [0, 1, 2] + [0] * 7, 0.25)
        with self.assertRaises(ValueError):
            stratified_split(X, y[:-1], 0.25)

    def test_metrics_reject_mismatched_or_invalid_scores(self):
        with self.assertRaises(ValueError):
            evaluate([0, 1, 1], [0.1, 0.9])          # length mismatch
        with self.assertRaises(ValueError):
            evaluate([0, 1], [0.1, 1.5])            # not a probability
        with self.assertRaises(ValueError):
            roc_auc([0, 2], [0.1, 0.9])             # label not 0/1
        with self.assertRaises(ValueError):
            evaluate([], [])

    def test_predict_before_fit_raises(self):
        with self.assertRaises(ValueError):
            LogisticRegression().predict_proba([[1.0, 2.0]])


class TestEndToEnd(unittest.TestCase):
    def test_model_learns_the_signal(self):
        customers = generate_customers(6000, 42)
        X = [c.feature_vector() for c in customers]
        y = [c.churned for c in customers]
        X_tr, y_tr, X_te, y_te = stratified_split(X, y, seed=42)
        scaler = StandardScaler()
        model = LogisticRegression(epochs=800).fit(
            scaler.fit_transform(X_tr), y_tr)
        metrics = evaluate(y_te, model.predict_proba(scaler.transform(X_te)))
        # Loss must fall and ranking quality must beat chance by a margin.
        self.assertLess(model.loss_history_[-1], model.loss_history_[0])
        self.assertGreater(metrics["roc_auc"], 0.75)
        # Sign check against the known generating process:
        # inactivity raises risk, products held lowers it.
        coef = dict(zip(FEATURES, model.weights_))
        self.assertGreater(coef["days_since_last_transaction"], 0)
        self.assertGreater(coef["support_tickets_6m"], 0)
        self.assertLess(coef["products_held"], 0)
        self.assertLess(coef["tenure_months"], 0)


if __name__ == "__main__":
    unittest.main()
