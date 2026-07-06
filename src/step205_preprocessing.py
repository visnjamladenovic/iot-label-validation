"""
KORAK 205: Predobrada podataka
---------------------------------
Cisti, kodira i normalizuje purifikovani skup (izlaz koraka 204) pre
treniranja modela. Sastoji se od:
  - uklanjanja nedostajucih vrednosti (ako ih ima)
  - kodiranja kategorickih atributa (protocol -> one-hot)
  - normalizacije numerickih atributa (StandardScaler)
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

NUMERIC_COLS = [
    "dst_port", "pkt_rate", "byte_rate", "avg_pkt_size",
    "duration_sec", "unique_dst_ips", "payload_entropy", "tcp_syn_ratio",
]
CATEGORICAL_COLS = ["protocol"]


def preprocess(
    df: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, LabelEncoder, list]:
    """
    Vraca (X, y, label_encoder, feature_names).
    X je numpy matrica spremna za treniranje (koraci 206/207).
    """
    df = df.copy()

    # 1) ciscenje - uklanjanje nedostajucih vrednosti
    before = len(df)
    df = df.dropna(subset=NUMERIC_COLS + CATEGORICAL_COLS + ["label"])
    removed = before - len(df)
    if removed:
        print(f"[205] Uklonjeno {removed} uzoraka sa nedostajucim vrednostima.")

    # 2) kodiranje kategorickih atributa (one-hot)
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    cat_encoded = encoder.fit_transform(df[CATEGORICAL_COLS])
    cat_feature_names = list(encoder.get_feature_names_out(CATEGORICAL_COLS))

    # 3) normalizacija numerickih atributa
    scaler = StandardScaler()
    num_scaled = scaler.fit_transform(df[NUMERIC_COLS])

    X = np.hstack([num_scaled, cat_encoded])
    feature_names = NUMERIC_COLS + cat_feature_names

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df["label"])

    return X, y, label_encoder, feature_names


if __name__ == "__main__":
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from step201_data_loader import load_iot_dataset
    from step202_203_signature_validator import load_signatures, validate_dataset, results_to_dataframe
    from step204_forensic_analysis import run_forensic_logging

    base = Path(__file__).resolve().parent.parent
    df = load_iot_dataset()
    sigs = load_signatures(base / "signatures" / "attack_signatures.json")
    results_df = results_to_dataframe(validate_dataset(df, sigs))
    purified = run_forensic_logging(df, results_df, base / "logs" / "forensic_evidence.jsonl")

    X, y, le, feat_names = preprocess(purified)
    print(f"X shape: {X.shape}, broj klasa: {len(le.classes_)}")
    print("Klase:", list(le.classes_))
    print("Feature names:", feat_names)
