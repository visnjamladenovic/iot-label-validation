"""
KORAK 201: Ucitavanje skupa podataka sa IoT uredjaja
------------------------------------------------------
Generise sintetcki skup mreznih tokova ciji je raspored atributa modelovan
po sablonu klasa iz Edge-IIoTset / TON_IoT (CCTV kamera, frizider, temperaturni
senzor - vidi Sliku 1 patentne prijave). Svaki uzorak dobija PRELIMINARNU
("deklarisanu") oznaku klase, pri cemu se kontrolisani procenat uzoraka
namerno pogresno obelezava da bi se simuliralo stanje opisano u "Tehnickom
problemu" patenta: heterogena, nestabilna mreza u kojoj ulazne oznake nisu
pouzdane.

Ovaj modul odgovara funkciji "server uredjaj za skladistenje podataka (108)"
iz koga softverski modul na "racunaru (107)" povlaci polazni skup podataka.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

IOT_DEVICES = ["CCTV_kamera_101", "Frizider_102", "Temperaturni_senzor_103"]

# Stvarna (latentna) distribucija klasa - ovo je "istina" koju cuva generator
# a koja NIJE vidljiva sistemu za validaciju (sistem vidi samo deklarisanu oznaku)
CLASS_GENERATORS = {
    "Normal": dict(
        protocol=lambda n: np.random.choice(["TCP", "UDP"], n, p=[0.7, 0.3]),
        dst_port=lambda n: np.random.choice([80, 443, 53, 22, 8080], n),
        pkt_rate=lambda n: np.random.uniform(1, 80, n),
        byte_rate=lambda n: np.random.uniform(50, 5000, n),
        avg_pkt_size=lambda n: np.random.uniform(200, 1500, n),
        duration_sec=lambda n: np.random.uniform(0.1, 30, n),
        unique_dst_ips=lambda n: np.random.randint(1, 4, n),
        payload_entropy=lambda n: np.random.uniform(3.5, 6.5, n),
        tcp_syn_ratio=lambda n: np.random.uniform(0.0, 0.3, n),
    ),
    "DDoS_UDP": dict(
        protocol=lambda n: np.array(["UDP"] * n),
        dst_port=lambda n: np.random.randint(0, 65535, n),
        pkt_rate=lambda n: np.random.uniform(500, 100000, n),
        byte_rate=lambda n: np.random.uniform(10000, 5000000, n),
        avg_pkt_size=lambda n: np.random.uniform(30, 150, n),
        duration_sec=lambda n: np.random.uniform(0.5, 120, n),
        unique_dst_ips=lambda n: np.ones(n, dtype=int),
        payload_entropy=lambda n: np.random.uniform(0.0, 3.0, n),
        tcp_syn_ratio=lambda n: np.zeros(n),
    ),
    "DDoS_TCP_SYN": dict(
        protocol=lambda n: np.array(["TCP"] * n),
        dst_port=lambda n: np.random.randint(0, 65535, n),
        pkt_rate=lambda n: np.random.uniform(300, 80000, n),
        byte_rate=lambda n: np.random.uniform(5000, 3000000, n),
        avg_pkt_size=lambda n: np.random.uniform(40, 100, n),
        duration_sec=lambda n: np.random.uniform(0.1, 60, n),
        unique_dst_ips=lambda n: np.ones(n, dtype=int),
        payload_entropy=lambda n: np.random.uniform(0.0, 2.0, n),
        tcp_syn_ratio=lambda n: np.random.uniform(0.85, 1.0, n),
    ),
    "Port_Scanning": dict(
        protocol=lambda n: np.array(["TCP"] * n),
        dst_port=lambda n: np.random.randint(1, 65535, n),
        pkt_rate=lambda n: np.random.uniform(10, 2000, n),
        byte_rate=lambda n: np.random.uniform(50, 2000, n),
        avg_pkt_size=lambda n: np.random.uniform(40, 80, n),
        duration_sec=lambda n: np.random.uniform(0.01, 5, n),
        unique_dst_ips=lambda n: np.random.randint(10, 5000, n),
        payload_entropy=lambda n: np.random.uniform(0.0, 2.0, n),
        tcp_syn_ratio=lambda n: np.random.uniform(0.7, 1.0, n),
    ),
    "MITM_ARP_Spoofing": dict(
        protocol=lambda n: np.random.choice(["ARP", "TCP"], n),
        dst_port=lambda n: np.random.randint(0, 65535, n),
        pkt_rate=lambda n: np.random.uniform(5, 300, n),
        byte_rate=lambda n: np.random.uniform(200, 20000, n),
        avg_pkt_size=lambda n: np.random.uniform(60, 600, n),
        duration_sec=lambda n: np.random.uniform(10, 600, n),
        unique_dst_ips=lambda n: np.random.randint(1, 6, n),
        payload_entropy=lambda n: np.random.uniform(3.0, 7.0, n),
        tcp_syn_ratio=lambda n: np.random.uniform(0.0, 0.4, n),
    ),
    "Backdoor": dict(
        protocol=lambda n: np.array(["TCP"] * n),
        dst_port=lambda n: np.random.randint(1024, 65535, n),
        pkt_rate=lambda n: np.random.uniform(0.5, 20, n),
        byte_rate=lambda n: np.random.uniform(100, 10000, n),
        avg_pkt_size=lambda n: np.random.uniform(100, 1400, n),
        duration_sec=lambda n: np.random.uniform(60, 7200, n),
        unique_dst_ips=lambda n: np.ones(n, dtype=int),
        payload_entropy=lambda n: np.random.uniform(6.5, 8.0, n),
        tcp_syn_ratio=lambda n: np.random.uniform(0.0, 0.1, n),
    ),
}

CLASS_NAMES = list(CLASS_GENERATORS.keys())
FEATURE_COLUMNS = [
    "protocol", "dst_port", "pkt_rate", "byte_rate", "avg_pkt_size",
    "duration_sec", "unique_dst_ips", "payload_entropy", "tcp_syn_ratio",
]


def _generate_class_block(class_name: str, n: int, rng_seed: int) -> pd.DataFrame:
    np.random.seed(rng_seed)
    gens = CLASS_GENERATORS[class_name]
    block = {col: gens[col](n) for col in FEATURE_COLUMNS}
    df = pd.DataFrame(block)
    df["true_label"] = class_name
    return df


def load_iot_dataset(
    n_per_class: int = 400,
    mislabel_fraction: float = 0.12,
    anomalous_fraction: float = 0.04,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    KORAK 201.

    Parametri
    ---------
    n_per_class: broj uzoraka po klasi (latentna/stvarna klasa)
    mislabel_fraction: udeo uzoraka kojima se DEKLARISANA oznaka namerno
        zameni nekom drugom POSTOJECOM klasom (simulira gresku u sistemu
        za obelezavanje - npr. pogresno mapiranje na izvoru)
    anomalous_fraction: udeo uzoraka kojima se atributi blago "zasume"
        tako da ne odgovaraju nijednom poznatom potpisu (simulira sum/
        nepoznatu pretnju koju treba karantinovati, a ne samo ispraviti)
    random_state: seme za reproducibilnost (bitno za prilog patentu)

    Vraca
    -----
    DataFrame sa kolonama atributa + 'true_label' (skriveno za potrebe
    evaluacije tacnosti validatora) + 'declared_label' (ono sto "vidi"
    sistem opisan u patentu, ekvivalent "preliminarnoj oznaci klase")
    + 'device_source' (CCTV kamera 101 / Frizider 102 / Temp. senzor 103)
    + 'sample_id'
    """
    rng = np.random.RandomState(random_state)
    blocks = [
        _generate_class_block(cls, n_per_class, random_state + i)
        for i, cls in enumerate(CLASS_NAMES)
    ]
    df = pd.concat(blocks, ignore_index=True)
    df = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    df.insert(0, "sample_id", [f"S{idx:06d}" for idx in range(len(df))])
    df["device_source"] = rng.choice(IOT_DEVICES, size=len(df))

    df["declared_label"] = df["true_label"]

    # --- namerno pogresno obelezavanje (greska na izvoru) ---
    n_mislabel = int(len(df) * mislabel_fraction)
    mislabel_idx = rng.choice(df.index, size=n_mislabel, replace=False)
    for idx in mislabel_idx:
        wrong_choices = [c for c in CLASS_NAMES if c != df.loc[idx, "true_label"]]
        df.loc[idx, "declared_label"] = rng.choice(wrong_choices)

    # --- ubacivanje anomalnih uzoraka koji ne odgovaraju NIJEDNOM potpisu ---
    remaining = df.index.difference(mislabel_idx)
    n_anom = int(len(df) * anomalous_fraction)
    anom_idx = rng.choice(remaining, size=n_anom, replace=False)
    df.loc[anom_idx, "pkt_rate"] = rng.uniform(150, 280, size=n_anom)
    df.loc[anom_idx, "payload_entropy"] = rng.uniform(3.1, 3.4, size=n_anom)
    df.loc[anom_idx, "tcp_syn_ratio"] = rng.uniform(0.4, 0.6, size=n_anom)
    df.loc[anom_idx, "unique_dst_ips"] = rng.randint(4, 9, size=n_anom)
    df["is_synthetically_anomalous"] = False
    df.loc[anom_idx, "is_synthetically_anomalous"] = True

    return df


if __name__ == "__main__":
    data = load_iot_dataset()
    print(data.head())
    print("\nUkupno uzoraka:", len(data))
    print("Distribucija deklarisanih oznaka:\n", data["declared_label"].value_counts())
    n_wrong = (data["declared_label"] != data["true_label"]).sum()
    print(f"\nStvarno pogresno obelezenih uzoraka: {n_wrong} ({n_wrong/len(data)*100:.1f}%)")
