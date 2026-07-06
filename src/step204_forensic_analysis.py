"""
KORAK 204: Forenzicka analiza mreznih obelezja validiranih uzoraka
---------------------------------------------------------------------
Iz validiranih (VALID + CORRECTED) uzoraka izdvajaju se kljucni atributi i
skladiste kao trajni digitalni dokazi - ekvivalent "server uredjaju za
skladistenje podataka (108)" iz patentne prijave. Karantinovani uzorci
(QUARANTINED) se TAKODJE belezi kao dokaz (forenzicki je vazno znati i sta
je odbaceno i zasto), ali se ne prosledjuju u korak 205/206.

Log se cuva u JSON Lines formatu (jedan dogadjaj po liniji) - format pogodan
za forenzicku reviziju (audit trail) jer je append-only i lako se parsira.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def run_forensic_logging(
    df: pd.DataFrame,
    results_df: pd.DataFrame,
    log_path: str | Path,
) -> pd.DataFrame:
    """
    Spaja sirove atribute (df) sa rezultatima validacije (results_df) i
    upisuje forenzicki zapis za svaki uzorak. Vraca DataFrame spreman za
    korak 205 (samo VALID + CORRECTED uzorci, sa konacnom/ispravljenom
    oznakom).
    """
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    merged = df.merge(results_df, on="sample_id", suffixes=("", "_result"))
    timestamp = datetime.now(timezone.utc).isoformat()

    with open(log_path, "w", encoding="utf-8") as f:
        for _, row in merged.iterrows():
            evidence = {
                "timestamp_utc": timestamp,
                "sample_id": row["sample_id"],
                "device_source": row["device_source"],
                "declared_label": row["declared_label"],
                "final_label": row["final_label"],
                "validation_status": row["status"],
                "matched_signature": row["matched_signature"],
                "retry_count": int(row["retry_count"]),
                "key_attributes": {
                    "protocol": row["protocol"],
                    "dst_port": int(row["dst_port"]),
                    "pkt_rate": round(float(row["pkt_rate"]), 3),
                    "byte_rate": round(float(row["byte_rate"]), 3),
                    "duration_sec": round(float(row["duration_sec"]), 3),
                    "unique_dst_ips": int(row["unique_dst_ips"]),
                    "payload_entropy": round(float(row["payload_entropy"]), 3),
                },
            }
            f.write(json.dumps(evidence, ensure_ascii=False) + "\n")

    # skup koji ide dalje u pipeline (purifikovan, sa konacnim oznakama)
    purified = merged[merged["status"].isin(["VALID", "CORRECTED"])].copy()
    purified["label"] = purified["final_label"]
    feature_cols = [
        "protocol", "dst_port", "pkt_rate", "byte_rate", "avg_pkt_size",
        "duration_sec", "unique_dst_ips", "payload_entropy", "tcp_syn_ratio",
    ]
    return purified[["sample_id", "label"] + feature_cols]


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from step201_data_loader import load_iot_dataset
    from step202_203_signature_validator import load_signatures, validate_dataset, results_to_dataframe

    base = Path(__file__).resolve().parent.parent
    df = load_iot_dataset()
    sigs = load_signatures(base / "signatures" / "attack_signatures.json")
    results = validate_dataset(df, sigs)
    results_df = results_to_dataframe(results)

    purified = run_forensic_logging(df, results_df, base / "logs" / "forensic_evidence.jsonl")
    print(f"Forenzicki log upisan, broj zapisa: {len(df)}")
    print(f"Skup za obucavanje (purifikovan) sadrzi {len(purified)} uzoraka")
    print(purified.head())
