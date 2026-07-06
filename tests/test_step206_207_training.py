import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from step206_207_training_evaluation import build_models, train_and_evaluate


def _toy_classification_data(n=300, n_classes=3, seed=0):
    rng = np.random.RandomState(seed)
    X = rng.normal(size=(n, 5))
    y = rng.randint(0, n_classes, size=n)
    # ubaci signal da klasifikacija ima smisla
    for c in range(n_classes):
        X[y == c, 0] += c * 5
    return X, y


def test_build_models_returns_expected_keys():
    models = build_models()
    assert "DecisionTree" in models
    assert "RandomForest" in models
    assert "LogisticRegression" in models


def test_train_and_evaluate_returns_report_per_model():
    X, y = _toy_classification_data()
    reports, trained, best_name = train_and_evaluate(X, y)
    model_names = {r.name for r in reports}
    assert model_names == set(build_models().keys())
    assert best_name in model_names


def test_metrics_are_within_valid_range():
    X, y = _toy_classification_data()
    reports, _, _ = train_and_evaluate(X, y)
    for r in reports:
        assert 0.0 <= r.accuracy <= 1.0
        assert 0.0 <= r.f1_macro <= 1.0


def test_best_model_has_highest_f1_among_reports():
    X, y = _toy_classification_data()
    reports, _, best_name = train_and_evaluate(X, y)
    best_f1 = max(r.f1_macro for r in reports)
    assert next(r.f1_macro for r in reports if r.name == best_name) == best_f1


def test_easily_separable_data_yields_high_accuracy():
    X, y = _toy_classification_data(n=400, n_classes=2, seed=1)
    X[y == 0, 0] -= 20
    X[y == 1, 0] += 20
    reports, _, _ = train_and_evaluate(X, y)
    assert max(r.accuracy for r in reports) > 0.9
