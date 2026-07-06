"""
KORAK 206: Treniranje vise modela
KORAK 207: Evaluacija i poredjenje modela, izbor najboljeg modela
---------------------------------------------------------------------
Simultano obucava vise klasifikatora mašinskog ucenja na predobradjenom
(purifikovanom) skupu, zatim ih poredi prema standardnim klasifikacionim
metrikama (accuracy, macro precision/recall/F1) i bira optimalni model
za implementaciju u "produkciono okruzenje" (korak iz Detaljnog opisa
pronalaska).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier
    _HAS_XGB = True
except ImportError:
    _HAS_XGB = False


def build_models(random_state: int = 42) -> Dict[str, object]:
    models = {
        "DecisionTree": DecisionTreeClassifier(max_depth=12, random_state=random_state),
        "RandomForest": RandomForestClassifier(
            n_estimators=150, max_depth=14, random_state=random_state, n_jobs=-1
        ),
        "LogisticRegression": LogisticRegression(
            max_iter=2000, random_state=random_state
        ),
    }
    if _HAS_XGB:
        models["XGBoost"] = XGBClassifier(
            n_estimators=150,
            max_depth=6,
            random_state=random_state,
            eval_metric="mlogloss",
            verbosity=0,
        )
    return models


@dataclass
class ModelReport:
    name: str
    accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float


def train_and_evaluate(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.25,
    random_state: int = 42,
) -> tuple[list[ModelReport], dict, str]:
    """
    KORAK 206 + 207.

    Vraca (lista ModelReport, recnik istreniranih modela, ime najboljeg
    modela po f1_macro).
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    models = build_models(random_state=random_state)
    trained_models: Dict[str, object] = {}
    reports: List[ModelReport] = []

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        report = ModelReport(
            name=name,
            accuracy=accuracy_score(y_test, preds),
            precision_macro=precision_score(y_test, preds, average="macro", zero_division=0),
            recall_macro=recall_score(y_test, preds, average="macro", zero_division=0),
            f1_macro=f1_score(y_test, preds, average="macro", zero_division=0),
        )
        reports.append(report)
        trained_models[name] = model

    best = max(reports, key=lambda r: r.f1_macro)
    return reports, trained_models, best.name


if __name__ == "__main__":
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from step201_data_loader import load_iot_dataset
    from step202_203_signature_validator import load_signatures, validate_dataset, results_to_dataframe
    from step204_forensic_analysis import run_forensic_logging
    from step205_preprocessing import preprocess

    base = Path(__file__).resolve().parent.parent
    df = load_iot_dataset()
    sigs = load_signatures(base / "signatures" / "attack_signatures.json")
    results_df = results_to_dataframe(validate_dataset(df, sigs))
    purified = run_forensic_logging(df, results_df, base / "logs" / "forensic_evidence.jsonl")
    X, y, le, feat_names = preprocess(purified)

    reports, models, best_name = train_and_evaluate(X, y)
    for r in reports:
        print(f"{r.name:20s} acc={r.accuracy:.4f}  prec={r.precision_macro:.4f}  "
              f"rec={r.recall_macro:.4f}  f1={r.f1_macro:.4f}")
    print(f"\nOptimalan model (korak 207): {best_name}")
