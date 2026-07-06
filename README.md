# Prototip implementacije — Patent Vol. 7

Računarski implementiran sistem za validaciju IoT skupova podataka primenom
analize mrežnih potpisa napada i digitalne forenzike.

Ovaj kod predstavlja **praktičnu osnovu (proof of concept)** za patentnu
prijavu i direktno implementira tok prikazan na **Slici 2** (dijagram toka)
i postupak zaštićen **Patentnim zahtevom 2**.

## Napomena o podacima

Zbog nedostupnosti direktnog mrežnog pristupa repozitorijumima realnih IoT
IDS skupova podataka (TON_IoT, Edge-IIoTset) u razvojnom okruženju, ovde je
implementiran **sintetički generator** (`src/step201_data_loader.py`) čija
je šema atributa modelovana po obrascima karakterističnim za navedene
skupove (brzina paketa, protokol, portovi, TCP zastavice, entropija
payload-a, broj jedinstvenih odredišnih IP adresa).

Generator namerno ubacuje kontrolisan procenat pogrešno obeleženih i
anomalnih uzoraka — to je neophodno da bi se demonstrirao i objektivno
izmerio **korak 202–203 (verifikacija/korekcija oznaka)**, koji je upravo
inventivni deo pronalaska. Realan dataset ne sadrži poznate greške u
obeležavanju, pa ne bi mogao da posluži za merenje efikasnosti validatora.
Kada bude dostupan pristup realnim podacima (TON_IoT / Edge-IIoTset),
dovoljno je zameniti `step201_data_loader.py` modulom koji učitava CSV sa
istim nazivima kolona — ostatak pipeline-a (202–207) ostaje nepromenjen.

## Mapiranje kod ↔ patent

| Korak (Slika 2) | Fajl | Patentni element |
|---|---|---|
| 201 — Učitavanje skupa podataka sa IoT uređaja | `src/step201_data_loader.py` | Server uređaj za skladištenje podataka (108) |
| 202 — Verifikacija klasifikacionih oznaka poređenjem potpisa napada | `src/step202_203_signature_validator.py` | Modul za validaciju klasifikacionih oznaka |
| 203 — Da li je oznaka ispravna? (DA/NE petlja) | `src/step202_203_signature_validator.py` | Povratna petlja za izolaciju i ponovnu proveru |
| 204 — Forenzička analiza mrežnih obeležja validiranih uzoraka | `src/step204_forensic_analysis.py` | Modul za forenzičku analizu obeležja, digitalni dokazi |
| 205 — Predobrada: čišćenje, kodiranje, normalizacija | `src/step205_preprocessing.py` | Modul za prethodnu obradu podataka |
| 206 — Treniranje više modela | `src/step206_207_training_evaluation.py` | Modul za treniranje (simultano obučavanje klasifikatora) |
| 207 — Evaluacija i poređenje modela | `src/step206_207_training_evaluation.py` | Modul za evaluaciju i poređenje, izbor optimalnog modela |
| Zahtev 3 (dostava rezultata na telefon/laptop) | *(van obima prototipa — interfejs/IoT slanje)* | Bazna stanica (110) → pametni telefon (111), laptop (112) |

Potpisi napada (matrice iz koraka 202) definisani su u
`signatures/attack_signatures.json` kao tehnički šabloni opsega vrednosti
po klasi pretnje (Normal, DDoS_UDP, DDoS_TCP_SYN, Port_Scanning,
MITM_ARP_Spoofing, Backdoor).

## Pokretanje

```bash
pip install -r requirements.txt

# pokretanje celog pipeline-a
python3 main.py
python3 main.py --n-per-class 1000 --mislabel-fraction 0.15

# pokretanje testova
PYTHONPATH=src pytest tests/ -v
```

## Izlazi

- `logs/forensic_evidence.jsonl` — forenzički log (korak 204), jedan JSON
  zapis po uzorku, sa konačnim statusom validacije i izdvojenim atributima.
- `reports/pipeline_report.json` — sažetak: distribucija statusa validacije,
  procenat uhvaćenih pogrešnih oznaka, metrike svih modela, i **poređenje
  performansi modela treniranog na validiranom vs. sirovom (nevalidiranom)
  skupu** — ovi brojevi mogu direktno potkrepiti komparativne tvrdnje u
  poglavlju "Stanje tehnike"/"Izlaganje suštine pronalaska".

## Struktura projekta

```
iot_label_validation/
├── main.py
├── requirements.txt
├── signatures/
│   └── attack_signatures.json       # potpisi napada (korak 202)
├── src/
│   ├── step201_data_loader.py
│   ├── step202_203_signature_validator.py
│   ├── step204_forensic_analysis.py
│   ├── step205_preprocessing.py
│   ├── step206_207_training_evaluation.py
│   └── pipeline.py                  # orkestrator + kontrolni eksperiment
├── tests/                           # 35 pytest testova, po koraku + integracioni
├── logs/                            # generisano pri pokretanju
└── reports/                         # generisano pri pokretanju
```

## Ograničenja prototipa (transparentno)

- Podaci su sintetički — pre objavljivanja rezultata u naučnom radu ili kao
  prilog patentu, poželjno je ponoviti merenje na realnom IoT IDS skupu.
- Potpisi napada (signature thresholds) su definisani na osnovu opštih,
  javno poznatih obrazaca ponašanja napada, ne na osnovu fitovanja na
  konkretan dataset — to je namerno, jer odgovara opisu iz patenta
  ("definisani tehnički šabloni"), ali znači da se thresholds mogu
  fino podešavati (tuning) za bolju preciznost na specifičnom okruženju.
- Korak vezan za Patentni zahtev 3 (dostava rezultata putem bazne stanice
  do telefona/laptopa) nije implementiran — to je deo koji se odnosi na
  fizički prenos/UI, van fokusa ML pipeline-a koji dokazuje koncept.
