import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from step201_data_loader import load_iot_dataset
from step202_203_signature_validator import (
    load_signatures,
    results_to_dataframe,
    validate_dataset,
)

SIGNATURES_PATH = Path(__file__).resolve().parent.parent / "signatures" / "attack_signatures.json"


@pytest.fixture(scope="module")
def signatures():
    return load_signatures(SIGNATURES_PATH)


def test_signatures_load_correctly(signatures):
    assert "Normal" in signatures
    assert "DDoS_UDP" in signatures
    assert "_opis" not in signatures  # opis treba da bude uklonjen


def test_correctly_labeled_sample_is_valid(signatures):
    df = load_iot_dataset(n_per_class=100, mislabel_fraction=0.0, anomalous_fraction=0.0)
    results = validate_dataset(df, signatures)
    res_df = results_to_dataframe(results)
    assert (res_df["status"] == "VALID").all()


def test_status_values_are_within_expected_set(signatures):
    df = load_iot_dataset(n_per_class=80)
    results = validate_dataset(df, signatures)
    res_df = results_to_dataframe(results)
    assert set(res_df["status"].unique()).issubset({"VALID", "CORRECTED", "QUARANTINED"})


def test_mislabeled_sample_gets_corrected_or_quarantined(signatures):
    df = load_iot_dataset(n_per_class=150, mislabel_fraction=0.15, anomalous_fraction=0.0)
    results = validate_dataset(df, signatures)
    res_df = results_to_dataframe(results)
    merged = df.merge(res_df, on="sample_id", suffixes=("", "_res"))
    actually_wrong = merged[merged["declared_label"] != merged["true_label"]]
    # vecina pogresno obelezenih treba da bude uhvacena (CORRECTED ili QUARANTINED)
    caught_ratio = (actually_wrong["status"] != "VALID").mean()
    assert caught_ratio > 0.9


def test_corrected_sample_recovers_true_label(signatures):
    df = load_iot_dataset(n_per_class=150, mislabel_fraction=0.15, anomalous_fraction=0.0)
    results = validate_dataset(df, signatures)
    res_df = results_to_dataframe(results)
    merged = df.merge(res_df, on="sample_id", suffixes=("", "_res"))
    corrected = merged[merged["status"] == "CORRECTED"]
    if len(corrected) > 0:
        accuracy_of_correction = (corrected["final_label"] == corrected["true_label"]).mean()
        assert accuracy_of_correction > 0.85


def test_anomalous_samples_tend_to_be_quarantined(signatures):
    df = load_iot_dataset(n_per_class=200, mislabel_fraction=0.0, anomalous_fraction=0.10)
    results = validate_dataset(df, signatures)
    res_df = results_to_dataframe(results)
    merged = df.merge(res_df, on="sample_id", suffixes=("", "_res"))
    anomalous = merged[merged["is_synthetically_anomalous"]]
    quarantine_ratio = (anomalous["status"] == "QUARANTINED").mean()
    assert quarantine_ratio > 0.8


def test_max_retry_zero_skips_correction_loop(signatures):
    df = load_iot_dataset(n_per_class=100, mislabel_fraction=0.15, anomalous_fraction=0.0)
    results = validate_dataset(df, signatures, max_retry=0)
    res_df = results_to_dataframe(results)
    # bez ponovne provere, nista ne moze biti CORRECTED
    assert (res_df["status"] != "CORRECTED").all()
