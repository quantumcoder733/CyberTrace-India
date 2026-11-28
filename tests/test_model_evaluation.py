"""Focused tests for imbalance-aware tone-classification metrics."""

import unittest

import numpy as np

from src.models.evaluator import CLASS_ORDER, evaluate_predictions


class ModelEvaluationTests(unittest.TestCase):
    def test_metrics_include_each_class_even_when_baseline_never_predicts_minority(self) -> None:
        actual = np.asarray(["negative", "neutral", "positive", "negative"])
        predicted = np.asarray(["negative", "negative", "negative", "negative"])

        result = evaluate_predictions(actual, predicted)

        self.assertEqual(result["accuracy"], 0.5)
        self.assertEqual(result["per_class"]["neutral"]["support"], 1)
        self.assertEqual(result["per_class"]["neutral"]["recall"], 0.0)
        self.assertEqual(result["per_class"]["positive"]["f1"], 0.0)
        self.assertEqual(result["confusion_matrix"], [[2, 0, 0], [1, 0, 0], [1, 0, 0]])
        self.assertEqual(tuple(result["per_class"]), CLASS_ORDER)
        self.assertIn("macro avg", result["classification_report"])

    def test_rejects_misaligned_or_unknown_labels(self) -> None:
        with self.assertRaisesRegex(ValueError, "same shape"):
            evaluate_predictions(np.asarray(["negative"]), np.asarray([]))
        with self.assertRaisesRegex(ValueError, "Unexpected tone labels"):
            evaluate_predictions(
                np.asarray(["unknown"]),
                np.asarray(["negative"]),
            )


if __name__ == "__main__":
    unittest.main()
