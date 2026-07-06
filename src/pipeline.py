"""
PIPELINE - povezuje korake 201-207 iz dijagrama toka (Slika 2, patentna
prijava "Racunarski implementirani sistem za validaciju skupova podataka
primenom analize mreznih potpisa napada i digitalne forenzike zasnovan na
internetu stvari").

Pored osnovnog toka, pipeline sprovodi i KONTROLNI EKSPERIMENT: trenira
identicne modele na NEVALIDIRANOM (sirovom) skupu podataka i poredi
rezultate sa modelima treniranim na PURIFIKOVANOM skupu (nakon koraka
202-205). Ova komparacija proizvodi konkretne, merljive brojke koje
potkrepljuju tvrdnju iz poglavlja "Stanje tehnike" da predmetni pronalazak
postize vecu tacnost detekcije u odnosu na sisteme koji ne sprovode
verifikaciju klasifikacionih oznaka.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from step201_data_loader import load_iot_dataset
from step202_203_signature_validator import (
    load_signatures,
    results_to_dataframe,
    validate_dataset,
)
from step204_forensic_analysis import run_forensic_logging
from step205_preprocessing import preprocess
from step206_207_training_evaluation import train_and_evaluate

BASE_DIR = Path(__file__).resolve().parent.parent
SIGNATURES_PATH = BASE_DIR / "signatures" / "attack_signatures.json"
LOG_PATH = BASE_DIR / "logs" / "forensic_evidence.jsonl"
REPORT_PATH = BASE_DIR / "reports" / "pipeline_report.json"


def run_pipeline(
    n_per_class: int = 400,
    mislabel_fraction: float = 0.12,
    anomalous_fraction: float = 0.04,
    random_state: int = 42,
    verbose: bool = True,
) -> dict:
    # KORAK 201
    df = load_iot_dataset(
        n_per_class=n_per_class,
        mislabel_fraction=mislabel_fraction,
        anomalous_fraction=anomalous_fraction,
        random_state=random_state,
    )

    # KORACI 202-203
    signatures = load_signatures(SIGNATURES_PATH)
    results = validate_dataset(df, signatures)
    results_df = results_to_dataframe(results)

    # KORAK 204
    purified = run_forensic_logging(df, results_df, LOG_PATH)

    # KORAK 205 (na purifikovanom skupu)
    X_valid, y_valid, le_valid, _ = preprocess(purified)

    # KORAK 206-207 (na purifikovanom skupu)
    reports_valid, _, best_valid = train_and_evaluate(X_valid, y_valid, random_state=random_state)

    # --- KONTROLNI EKSPERIMENT: identican pipeline ali BEZ koraka 202-204 ---
    # (trenira se direktno na deklarisanim, neprovereni oznakama)
    raw = df.copy()
    raw["label"] = raw["declared_label"]
    X_raw, y_raw, le_raw, _ = preprocess(raw)
    reports_raw, _, best_raw = train_and_evaluate(X_raw, y_raw, random_state=random_state)

    # status validacije - sazetak
    status_counts = results_df["status"].value_counts().to_dict()
    n_actually_wrong = int((df["declared_label"] != df["true_label"]).sum())
    n_caught = int(
        results_df.merge(df[["sample_id", "declared_label", "true_label"]], on="sample_id", suffixes=("", "_orig"))
        .query("declared_label != true_label and status != 'VALID'")
        .shape[0]
    )

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "total_samples": len(df),
            "classes": sorted(df["true_label"].unique().tolist()),
            "injected_mislabel_fraction": mislabel_fraction,
            "injected_anomalous_fraction": anomalous_fraction,
            "actually_wrong_labels": n_actually_wrong,
        },
        "validation_step_202_203": {
            "status_counts": status_counts,
            "mislabeled_caught": n_caught,
            "mislabel_detection_rate_pct": round(n_caught / max(n_actually_wrong, 1) * 100, 2),
        },
        "best_model_on_validated_data": {
            "model": best_valid,
            "metrics": [asdict(r) for r in reports_valid if r.name == best_valid][0],
        },
        "best_model_on_raw_unvalidated_data": {
            "model": best_raw,
            "metrics": [asdict(r) for r in reports_raw if r.name == best_raw][0],
        },
        "all_models_validated_data": [asdict(r) for r in reports_valid],
        "all_models_raw_data": [asdict(r) for r in reports_raw],
    }

    improvement = (
        summary["best_model_on_validated_data"]["metrics"]["f1_macro"]
        - summary["best_model_on_raw_unvalidated_data"]["metrics"]["f1_macro"]
    )
    summary["f1_macro_improvement_validated_vs_raw"] = round(improvement, 4)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    if verbose:
        _print_summary(summary)

    return summary


def _print_summary(summary: dict) -> None:
    print("=" * 70)
    print("IZVESTAJ PIPELINE-A (koraci 201-207)")
    print("=" * 70)
    ds = summary["dataset"]
    print(f"Ukupno uzoraka: {ds['total_samples']}  |  Klase: {', '.join(ds['classes'])}")
    print(f"Stvarno pogresno obelezenih (namerno ubaceno): {ds['actually_wrong_labels']}")

    val = summary["validation_step_202_203"]
    print(f"\nStatus validacije (korak 202-203): {val['status_counts']}")
    print(f"Procenat uhvacenih pogresnih oznaka: {val['mislabel_detection_rate_pct']}%")

    print("\n--- Poredjenje: PURIFIKOVAN (validiran) vs. SIROV (nevalidiran) skup ---")
    bv = summary["best_model_on_validated_data"]
    br = summary["best_model_on_raw_unvalidated_data"]
    print(f"Najbolji model na VALIDIRANOM skupu:  {bv['model']:18s} f1_macro={bv['metrics']['f1_macro']:.4f}")
    print(f"Najbolji model na SIROVOM skupu:       {br['model']:18s} f1_macro={br['metrics']['f1_macro']:.4f}")
    print(f"\n>>> Poboljsanje f1_macro zahvaljujuci koraku validacije: "
          f"{summary['f1_macro_improvement_validated_vs_raw']:+.4f}")
    print(f"\nForenzicki log: {LOG_PATH}")
    print(f"Pun izvestaj: {REPORT_PATH}")


if __name__ == "__main__":
    run_pipeline()
