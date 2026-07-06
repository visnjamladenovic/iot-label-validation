import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from step201_data_loader import load_iot_dataset
from step202_203_signature_validator import (
    load_signatures,
    results_to_dataframe,
    validate_dataset,
)
from step204_forensic_analysis import run_forensic_logging

SIGNATURES_PATH = Path(__file__).resolve().parent.parent / "signatures" / "attack_signatures.json"


@pytest.fixture
def validated_data(tmp_path):
    df = load_iot_dataset(n_per_class=50)
    sigs = load_signatures(SIGNATURES_PATH)
    results_df = results_to_dataframe(validate_dataset(df, sigs))
    log_path = tmp_path / "forensic_evidence.jsonl"
    purified = run_forensic_logging(df, results_df, log_path)
    return df, results_df, purified, log_path


def test_log_file_is_created(validated_data):
    _, _, _, log_path = validated_data
    assert log_path.exists()


def test_log_has_one_entry_per_original_sample(validated_data):
    df, _, _, log_path = validated_data
    with open(log_path) as f:
        lines = f.readlines()
    assert len(lines) == len(df)


def test_log_entries_are_valid_json_with_required_fields(validated_data):
    _, _, _, log_path = validated_data
    with open(log_path) as f:
        first = json.loads(f.readline())
    required = {
        "timestamp_utc", "sample_id", "device_source", "declared_label",
        "final_label", "validation_status", "key_attributes",
    }
    assert required.issubset(set(first.keys()))


def test_purified_dataset_excludes_quarantined(validated_data):
    _, results_df, purified, _ = validated_data
    quarantined_ids = set(results_df[results_df["status"] == "QUARANTINED"]["sample_id"])
    purified_ids = set(purified["sample_id"])
    assert quarantined_ids.isdisjoint(purified_ids)


def test_purified_dataset_has_label_column(validated_data):
    _, _, purified, _ = validated_data
    assert "label" in purified.columns
    assert purified["label"].notna().all()
