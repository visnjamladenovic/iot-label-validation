import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from step205_preprocessing import preprocess


def _toy_df():
    return pd.DataFrame({
        "sample_id": ["S1", "S2", "S3", "S4"],
        "label": ["Normal", "DDoS_UDP", "Normal", "Backdoor"],
        "protocol": ["TCP", "UDP", "TCP", "TCP"],
        "dst_port": [80, 5000, 443, 9999],
        "pkt_rate": [10.0, 9000.0, 15.0, 2.0],
        "byte_rate": [100.0, 50000.0, 200.0, 500.0],
        "avg_pkt_size": [500.0, 80.0, 600.0, 900.0],
        "duration_sec": [5.0, 10.0, 3.0, 1000.0],
        "unique_dst_ips": [1, 1, 2, 1],
        "payload_entropy": [4.0, 1.0, 4.5, 7.5],
        "tcp_syn_ratio": [0.1, 0.0, 0.05, 0.02],
    })


def test_output_shapes_are_consistent():
    df = _toy_df()
    X, y, le, feat_names = preprocess(df)
    assert X.shape[0] == len(df)
    assert len(y) == len(df)
    assert X.shape[1] == len(feat_names)


def test_numeric_features_are_standardized():
    df = _toy_df()
    X, y, le, feat_names = preprocess(df)
    numeric_block = X[:, :8]
    assert abs(numeric_block.mean()) < 1e-6


def test_label_encoder_recovers_original_labels():
    df = _toy_df()
    X, y, le, feat_names = preprocess(df)
    decoded = le.inverse_transform(y)
    assert set(decoded) == set(df["label"])


def test_missing_values_are_dropped():
    df = _toy_df()
    df.loc[0, "pkt_rate"] = np.nan
    X, y, le, feat_names = preprocess(df)
    assert X.shape[0] == len(df) - 1


def test_protocol_is_one_hot_encoded():
    df = _toy_df()
    X, y, le, feat_names = preprocess(df)
    protocol_cols = [f for f in feat_names if f.startswith("protocol_")]
    assert len(protocol_cols) >= 2
