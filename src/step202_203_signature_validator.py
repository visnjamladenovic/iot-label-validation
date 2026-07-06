"""
KORACI 202 i 203: Verifikacija klasifikacionih oznaka poredjenjem potpisa
napada / Da li je oznaka ispravna?
---------------------------------------------------------------------------
Ovo je inventivni korak pronalaska. Za svaki uzorak:

  1. Provera da li atributi uzorka odgovaraju potpisu DEKLARISANE klase.
     -> ako DA: oznaka je potvrdjena, status = "VALID"

  2. Ako NE odgovara, sistem ne odbacuje uzorak odmah - u skladu sa
     patentnim zahtevom ("u slucaju neispravne oznake... sistem... izoluje
     uzorak i vraca ga na ponovnu proveru"), izolovani uzorak se ponovo
     provera, ovog puta poredjenjem sa SVIM poznatim potpisima:
        a) ako se pronadje potpis kome uzorak ODGOVARA -> oznaka se
           ispravlja (status = "CORRECTED"), uzorak ostaje u skupu
        b) ako se ne pronadje odgovarajuci potpis ni nakon ponovne
           provere -> uzorak se trajno izoluje/karantinuje
           (status = "QUARANTINED") i ne ulazi u skup za obucavanje,
           ali se kao forenzicki dokaz cuva (korak 204)

Maksimalan broj ponovnih provera je parametrizovan (max_retry), cime se
sprecava beskonacna petlja opisana implicitno u dijagramu toka (Slika 2).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import pandas as pd


@dataclass
class ValidationResult:
    sample_id: str
    declared_label: str
    final_label: str
    status: str  # "VALID" | "CORRECTED" | "QUARANTINED"
    matched_signature: str | None
    retry_count: int


def load_signatures(path: str | Path) -> Dict[str, Dict]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    raw.pop("_opis", None)
    return raw


def _matches_signature(row: pd.Series, signature: Dict) -> bool:
    for attr, constraint in signature.items():
        value = row[attr]
        if isinstance(constraint, list) and len(constraint) == 2 and not isinstance(constraint[0], str):
            low, high = constraint
            if not (low <= value <= high):
                return False
        else:
            # kategoricki atribut (lista dozvoljenih vrednosti, npr. protokol)
            if value not in constraint:
                return False
    return True


def validate_dataset(
    df: pd.DataFrame,
    signatures: Dict[str, Dict],
    max_retry: int = 1,
) -> List[ValidationResult]:
    """
    Sprovodi korake 202 (verifikacija poredjenjem potpisa) i 203 (odluka o
    ispravnosti) nad celim skupom podataka. Vraca listu ValidationResult,
    jedan po uzorku, koja se koristi u koraku 204 za forenzicko logovanje
    i u koraku 205 za filtriranje skupa za obucavanje.
    """
    results: List[ValidationResult] = []

    for _, row in df.iterrows():
        declared = row["declared_label"]
        retry_count = 0

        # --- prvi pokusaj: provera prema DEKLARISANOJ klasi (korak 202) ---
        if declared in signatures and _matches_signature(row, signatures[declared]):
            results.append(
                ValidationResult(
                    sample_id=row["sample_id"],
                    declared_label=declared,
                    final_label=declared,
                    status="VALID",
                    matched_signature=declared,
                    retry_count=retry_count,
                )
            )
            continue

        # --- korak 203: oznaka NIJE ispravna -> povratna petlja ---
        # uzorak se izoluje i ponovo provera (ovog puta protiv svih potpisa)
        matched = None
        while retry_count < max_retry and matched is None:
            retry_count += 1
            for candidate_label, sig in signatures.items():
                if candidate_label == declared:
                    continue  # vec smo proverili ovu, nije odgovaralo
                if _matches_signature(row, sig):
                    matched = candidate_label
                    break

        if matched is not None:
            results.append(
                ValidationResult(
                    sample_id=row["sample_id"],
                    declared_label=declared,
                    final_label=matched,
                    status="CORRECTED",
                    matched_signature=matched,
                    retry_count=retry_count,
                )
            )
        else:
            results.append(
                ValidationResult(
                    sample_id=row["sample_id"],
                    declared_label=declared,
                    final_label=declared,
                    status="QUARANTINED",
                    matched_signature=None,
                    retry_count=retry_count,
                )
            )

    return results


def results_to_dataframe(results: List[ValidationResult]) -> pd.DataFrame:
    return pd.DataFrame([r.__dict__ for r in results])


if __name__ == "__main__":
    from step201_data_loader import load_iot_dataset

    df = load_iot_dataset()
    sigs = load_signatures(Path(__file__).resolve().parent.parent / "signatures" / "attack_signatures.json")
    results = validate_dataset(df, sigs)
    res_df = results_to_dataframe(results)

    print(res_df["status"].value_counts())
    print("\nUdeo ispravno detektovanih gresaka u obelezavanju (CORRECTED + QUARANTINED "
          "od ukupnog broja stvarno pogresno obelezenih):")
    merged = df.merge(res_df, on="sample_id", suffixes=("", "_result"))
    actually_wrong = merged[merged["declared_label"] != merged["true_label"]]
    caught = actually_wrong[actually_wrong["status"] != "VALID"]
    print(f"{len(caught)} / {len(actually_wrong)} = {len(caught) / max(len(actually_wrong), 1) * 100:.1f}%")
