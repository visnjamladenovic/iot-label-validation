import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from step201_data_loader import CLASS_NAMES, FEATURE_COLUMNS, load_iot_dataset


def test_dataset_has_expected_columns():
    df = load_iot_dataset(n_per_class=20)
    expected = set(FEATURE_COLUMNS) | {
        "sample_id", "device_source", "true_label", "declared_label",
        "is_synthetically_anomalous",
    }
    assert expected.issubset(set(df.columns))


def test_dataset_size_matches_request():
    df = load_iot_dataset(n_per_class=50)
    assert len(df) == 50 * len(CLASS_NAMES)


def test_sample_ids_are_unique():
    df = load_iot_dataset(n_per_class=30)
    assert df["sample_id"].is_unique


def test_mislabel_fraction_is_approximately_applied():
    df = load_iot_dataset(n_per_class=200, mislabel_fraction=0.10, anomalous_fraction=0.0)
    wrong = (df["declared_label"] != df["true_label"]).sum()
    expected = int(len(df) * 0.10)
    assert wrong == expected


def test_zero_mislabel_fraction_produces_clean_labels():
    df = load_iot_dataset(n_per_class=50, mislabel_fraction=0.0, anomalous_fraction=0.0)
    assert (df["declared_label"] == df["true_label"]).all()


def test_reproducibility_with_fixed_seed():
    df1 = load_iot_dataset(n_per_class=40, random_state=7)
    df2 = load_iot_dataset(n_per_class=40, random_state=7)
    assert df1["declared_label"].tolist() == df2["declared_label"].tolist()


def test_all_declared_labels_are_known_classes():
    df = load_iot_dataset(n_per_class=60)
    assert set(df["declared_label"].unique()).issubset(set(CLASS_NAMES))
