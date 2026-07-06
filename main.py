#!/usr/bin/env python3
"""
Ulazna tacka sistema za validaciju IoT skupova podataka primenom analize
mreznih potpisa napada i digitalne forenzike.

Pokretanje:
    python3 main.py
    python3 main.py --n-per-class 1000 --mislabel-fraction 0.15

Implementira kompletan tok iz Slike 2 patentne prijave (koraci 201-207).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from pipeline import run_pipeline


def main():
    parser = argparse.ArgumentParser(
        description="Sistem za validaciju IoT skupova podataka (koraci 201-207)."
    )
    parser.add_argument("--n-per-class", type=int, default=400,
                         help="Broj sintetickih uzoraka po klasi (default: 400)")
    parser.add_argument("--mislabel-fraction", type=float, default=0.12,
                         help="Udeo namerno pogresno obelezenih uzoraka (default: 0.12)")
    parser.add_argument("--anomalous-fraction", type=float, default=0.04,
                         help="Udeo anomalnih (nepoznatih) uzoraka (default: 0.04)")
    parser.add_argument("--seed", type=int, default=42,
                         help="Seme za reproducibilnost (default: 42)")
    args = parser.parse_args()

    run_pipeline(
        n_per_class=args.n_per_class,
        mislabel_fraction=args.mislabel_fraction,
        anomalous_fraction=args.anomalous_fraction,
        random_state=args.seed,
        verbose=True,
    )


if __name__ == "__main__":
    main()
