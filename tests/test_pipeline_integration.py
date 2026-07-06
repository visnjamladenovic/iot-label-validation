import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from pipeline import run_pipeline


def test_pipeline_runs_end_to_end_without_errors():
    summary = run_pipeline(n_per_class=60, verbose=False)
    assert summary is not None


def test_pipeline_summary_has_required_sections():
    summary = run_pipeline(n_per_class=60, verbose=False)
    required = {
        "dataset", "validation_step_202_203",
        "best_model_on_validated_data", "best_model_on_raw_unvalidated_data",
        "f1_macro_improvement_validated_vs_raw",
    }
    assert required.issubset(set(summary.keys()))


def test_validation_catches_most_injected_mislabels():
    summary = run_pipeline(n_per_class=80, mislabel_fraction=0.15, verbose=False)
    assert summary["validation_step_202_203"]["mislabel_detection_rate_pct"] > 90.0


def test_validated_pipeline_is_not_worse_than_raw():
    """
    Sustinska tvrdnja patenta: validacija oznaka pre treniranja ne smanjuje
    kvalitet modela (po pravilu ga poboljsava ili ostavlja nepromenjenim
    u odnosu na treniranje na neprovereni - 'sirovim' - podacima).
    """
    summary = run_pipeline(n_per_class=100, mislabel_fraction=0.12, verbose=False)
    assert summary["f1_macro_improvement_validated_vs_raw"] >= -0.02


def test_report_file_is_written_and_valid_json():
    from pipeline import REPORT_PATH
    run_pipeline(n_per_class=50, verbose=False)
    assert REPORT_PATH.exists()
    with open(REPORT_PATH, encoding="utf-8") as f:
        data = json.load(f)
    assert "dataset" in data


def test_pipeline_is_reproducible_with_same_seed():
    s1 = run_pipeline(n_per_class=60, random_state=11, verbose=False)
    s2 = run_pipeline(n_per_class=60, random_state=11, verbose=False)
    assert s1["dataset"]["actually_wrong_labels"] == s2["dataset"]["actually_wrong_labels"]
    assert s1["validation_step_202_203"]["status_counts"] == s2["validation_step_202_203"]["status_counts"]
