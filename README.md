# From Raw Data to Results

**Emne:** DTE-2602 – Introduksjon til maskinlæring og AI  
**Institusjon:** UiT – Norges arktiske universitet  
**Semester:** Høst 2026  
**Prosjekt:** Graded Project 2  
**Programmeringsspråk:** Python 3.15.2

---

## Innholdsfortegnelse

1. [Introduksjon](#1-introduksjon)
2. [Datasett](#2-datasett)
3. [Prosjektstruktur](#3-prosjektstruktur)
4. [Installasjon](#4-installasjon)
5. [Kjøring av programmet](#5-kjøring-av-programmet)
6. [Metode og dataflyt](#6-metode-og-dataflyt)
7. [Resultater](#7-resultater)
8. [Testing og kvalitetssikring](#8-testing-og-kvalitetssikring)
9. [Reproduserbarhet](#9-reproduserbarhet)
10. [Avhengigheter](#10-avhengigheter)
11. [Begrensninger](#11-begrensninger)
12. [Bruk av kunstig intelligens](#12-bruk-av-kunstig-intelligens)
13. [Referanser](#13-referanser)

---

## 1. Introduksjon

Dette prosjektet er utviklet som en del av emnet DTE-2602 ved UiT – Norges arktiske universitet. Formålet er å implementere en komplett maskinlæringsprosess, fra innlesing og analyse av rådata til modelltrening, evaluering og presentasjon av resultater.

Prosjektet tar utgangspunkt i et datasett for kronisk nyresykdom (Chronic Kidney Disease, CKD) og undersøker hvordan ulike klassifikasjonsalgoritmer og preprocessing-strategier påvirker modellenes prediksjonsevne.

Implementasjonen er modulbasert, med separat ansvar for databehandling, preprocessing, modelltrening, eksperimenter, evaluering, visualisering og resultateksport.

Følgende klassifikatorer benyttes:

- Dummy Classifier (baseline)
- K-Nearest Neighbors (k-NN)
- Perceptron
- Decision Tree

## 2. Datasett

Prosjektet benytter Chronic Kidney Disease-datasettet fra UCI Machine Learning Repository. Datasettet inneholder medisinske observasjoner som benyttes til binær klassifikasjon av kronisk nyresykdom.

### 2.1 Datakilde

- **Navn:** Chronic Kidney Disease
- **Utgiver:** UCI Machine Learning Repository
- **Datasett-ID:** 336
- **DOI:** 10.24432/C5G020

Datasettet kan lastes ned fra UCI Machine Learning Repository:

https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease

Datasettfilen plasseres i følgende mappe:

```text
data/chronic_kidney_disease.arff
```

### 2.2 Datasettets egenskaper

| Egenskap | Verdi |
|---|---:|
| Antall observasjoner | 400 |
| Antall features | 24 |
| Antall target-variabler | 1 |
| Numeriske features | 11 |
| Ordinale features | 3 |
| Nominelle features | 10 |
| Observasjoner med CKD | 250 |
| Observasjoner uten CKD | 150 |
| Treningsobservasjoner | 320 |
| Testobservasjoner | 80 |

Target-variabelen er `cls`, med følgende klasseverdier:

- `ckd`
- `notckd`

Datasettet inneholder manglende verdier og enkelte strukturelt feilformaterte observasjoner. Disse håndteres gjennom prosjektets innlesings- og preprocessing-mekanismer.

## 3. Prosjektstruktur

Prosjektet er organisert etter ansvarsområder for å gjøre implementasjonen oversiktlig, testbar og vedlikeholdbar.

```text
Raw_Data_To_Results/
├── .gitignore
├── README.md
├── main.py
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
├── requirements-lock.txt
│
├── data/
│   └── chronic_kidney_disease.arff
│
├── results/
│   ├── figures/
│   └── tables/
│
├── src/
│   ├── config/
│   │   ├── experiments.py
│   │   ├── hyperparameters.py
│   │   ├── paths.py
│   │   └── settings.py
│   │
│   ├── dataset/
│   │   ├── dataset_loader.py
│   │   ├── dataset_splitter.py
│   │   ├── dataset_analyzer.py
│   │   └── dataset_cleaner.py
│   │
│   ├── preprocessing/
│   │   └── dataset_preprocessor.py
│   │
│   ├── models/
│   │   ├── model_trainer.py
│   │   └── model_evaluator.py
│   │
│   ├── experiments/
│   │   └── preprocessing_experiment.py
│   │
│   ├── schemas/
│   │   ├── dataset.py
│   │   ├── experiments.py
│   │   └── models.py
│   │
│   ├── visualization/
│   │   ├── dataset_plotter.py
│   │   └── model_plotter.py
│   │
│   └── utils/
│       ├── result_exporter.py
│       └── type_utils.py
│
└── tests/
    ├── conftest.py
    ├── test_data/
    │   └── test_data.txt
    ├── test_dataset_loader.py
    ├── test_dataset_splitter.py
    ├── test_dataset_analyzer.py
    ├── test_dataset_cleaner.py
    ├── test_dataset_preprocessor.py
    ├── test_model_trainer.py
    ├── test_model_evaluator.py
    ├── test_preprocessing_experiment.py
    ├── test_dataset_plotter.py
    ├── test_model_plotter.py
    ├── test_result_exporter.py
    └── test_type_utils.py
```

### 3.1 Modulansvar

| Modul | Ansvarsområde |
|---|---|
| `config` | Filstier, innstillinger, hyperparametere og eksperimentkonfigurasjon |
| `dataset` | Innlesing, splitting, analyse og datarensing |
| `preprocessing` | Imputering, encoding og skalering |
| `models` | Modelltrening, hyperparameteroptimalisering og evaluering |
| `experiments` | Sammenligning av preprocessing-strategier |
| `schemas` | Datamodeller, typealiaser og resultatstrukturer |
| `visualization` | Generering av figurer |
| `utils` | Hjelpefunksjoner og resultateksport |
| `tests` | Automatiserte enhets- og integrasjonstester |

## 4. Installasjon

Prosjektet er utviklet og testet med Python 3.15.2 i et Linux-miljø gjennom Windows Subsystem for Linux (WSL).

Pakkehåndteringsverktøyet `uv` er benyttet under utviklingen. Prosjektet kan også installeres ved hjelp av ordinær `pip`.

### 4.1 Installasjon med uv

Naviger til prosjektroten og opprett et virtuelt miljø:

```bash
uv venv --python 3.15.2
source .venv/bin/activate
```

Installer produksjonsavhengighetene:

```bash
uv pip install -r requirements.txt
```

### 4.2 Installasjon med pip

Alternativt kan et virtuelt miljø opprettes med Python:

```bash
python -m venv .venv
source .venv/bin/activate
```

Installer deretter nødvendige avhengigheter:

```bash
python -m pip install -r requirements.txt
```

### 4.3 Aktivering på Windows

Ved bruk av PowerShell utenfor WSL aktiveres det virtuelle miljøet med:

```powershell
.venv\Scripts\Activate.ps1
```

### 4.4 Utviklingsmiljø

For å installere nødvendige verktøy for testing og statisk kodeanalyse:

```bash
uv pip install -r requirements-dev.txt
```

Alternativt:

```bash
python -m pip install -r requirements-dev.txt
```

## 5. Kjøring av programmet

Programmet har ett sentralt inngangspunkt, `main.py`, som koordinerer hele maskinlæringsprosessen.

Kontroller at datasettet ligger i riktig mappe, og kjør følgende kommando fra prosjektroten:

```bash
python main.py
```

Programmet gjennomfører automatisk:

1. Innlesing og strukturell validering av datasettet.
2. Stratifisert splitting i trenings- og testsett.
3. Analyse av treningsdata.
4. Datarensing og preprocessing.
5. Modelltrening og hyperparameteroptimalisering.
6. Sammenligning av preprocessing-strategier.
7. Evaluering av valgt modell på testsettet.
8. Generering av figurer og resultattabeller.
9. Eksport av resultater.

Genererte resultater lagres i:

```text
results/figures/
results/tables/
```

## 6. Metode og dataflyt

Maskinlæringsprosessen er organisert som en sammenhengende pipeline med tydelig separasjon mellom treningsdata, valideringsdata og testdata.

```mermaid
flowchart TD
    A[Raw ARFF dataset] --> B[DatasetLoader]
    B --> C[DatasetSplitter]

    C --> D[Training data]
    C --> E[Test data]

    D --> F[DatasetAnalyzer]
    F --> G[DatasetPlotter]

    D --> H[ModelTrainer]
    H --> I[Preprocessing pipeline]
    I --> J[GridSearchCV]
    J --> K[Best fitted model]

    J --> L[PreprocessingExperiment]

    K --> M[ModelEvaluator]
    E --> M

    L --> N[ModelPlotter]
    M --> N

    F --> O[ResultExporter]
    J --> O
    L --> O
    M --> O
```

### 6.1 Datasplitting

Datasettet deles stratifisert i 80 % treningsdata og 20 % testdata. Stratifisering benyttes for å bevare klassefordelingen mellom datasettene.

| Parameter | Verdi |
|---|---:|
| Treningsandel | 80 % |
| Testandel | 20 % |
| Random state | 42 |
| Stratifisering | Aktivert |

Testsettet holdes utenfor modelltrening og hyperparameteroptimalisering.

### 6.2 Preprocessing

Preprocessing implementeres ved hjelp av `Pipeline` og `ColumnTransformer` fra scikit-learn.

| Featuretype | Imputering | Transformasjon |
|---|---|---|
| Numerisk | Median eller gjennomsnitt | Valgfri StandardScaler |
| Ordinal | Mest frekvente verdi | OrdinalEncoder |
| Nominell | Mest frekvente verdi | OneHotEncoder |

Datarensing inngår i pipelinen. Ugyldige verdier konverteres til manglende verdier før imputering.

Preprocessing tilpasses treningsdataene innenfor hver kryssvalideringsfold for å redusere risikoen for datalekkasje.

### 6.3 Modelltrening

Modellene trenes og optimaliseres ved hjelp av `GridSearchCV`.
Modelltreningen benytter multi-metric scoring, der både Macro-F1
og accuracy beregnes for hver hyperparameterkombinasjon.

Macro-F1 benyttes som primær metrikk for modellseleksjon.
Accuracy rapporteres som en supplerende metrikk for sammenligning
med den endelige evalueringen på testsettet.

| Parameter | Verdi |
|---|---|
| Kryssvalidering | StratifiedKFold |
| Antall folds | 5 |
| Scoring | Macro-F1 og accuracy |
| Primær modellseleksjonsmetrikk | Macro-F1 |
| Random state | 42 |
| Shuffle | True |
| Refit | f1_macro |
| Return train score | True |

Begge metrikkene rapporteres for den samme hyperparameterkombinasjonen,
valgt på grunnlag av høyest gjennomsnittlig Macro-F1.

Hyperparameterkombinasjonene er definert i:

`src/config/hyperparameters.py`

Scoring-konfigurasjonen er definert i:

`src/config/settings.py`

### 6.4 Preprocessing-eksperimenter

Fire preprocessing-konfigurasjoner sammenlignes for hver av de tre ordinære klassifikatorene.

| Konfigurasjon | Numerisk imputering | Skalering |
|---|---|---|
| `median_scaled` | Median | Ja |
| `mean_scaled` | Gjennomsnitt | Ja |
| `median_unscaled` | Median | Nei |
| `mean_unscaled` | Gjennomsnitt | Nei |

Dette gir totalt 12 preprocessing-eksperimenter.

Eksperimentene gjennomføres med de tidligere valgte hyperparameterne for hver klassifikator. Hyperparameterne optimaliseres derfor ikke på nytt for hver preprocessing-konfigurasjon.

### 6.5 Modellevaluering

Den valgte modellen evalueres på det separate testsettet ved hjelp av følgende metrikker:

- Accuracy
- Macro-precision
- Macro-recall
- Macro-F1
- Confusion matrix
- Classification report

Feilklassifiserte observasjoner eksporteres separat for videre analyse.

## 7. Resultater

Resultatene fra modelltreningen, preprocessing-eksperimentene
og den endelige evalueringen presenteres gjennom figurer og
eksporterte resultattabeller.

### 7.1 Modelltrening – Macro-F1

Følgende resultater ble registrert ved femfolds stratifisert
kryssvalidering på treningssettet:

| Modell | Mean train F1 | Mean CV F1 | CV-standardavvik | Generalization gap |
|---|---:|---:|---:|---:|
| Baseline | 0,384615 | 0,384615 | 0,000000 | 0,000000 |
| k-NN | 0,981017 | 0,977093 | 0,019602 | 0,003923 |
| Perceptron | 0,998326 | 0,996693 | 0,006613 | 0,001633 |
| Decision Tree | 0,996656 | 0,983244 | 0,018416 | 0,013412 |

Perceptron oppnådde høyest gjennomsnittlig Macro-F1 ved
kryssvalidering og ble derfor valgt for endelig evaluering.

### 7.2 Modelltrening – Accuracy

| Modell | Mean train accuracy | Mean CV accuracy | CV-standardavvik |
|---|---:|---:|---:|
| Baseline | 0,625000 | 0,625000 | 0,000000 |
| k-NN | 0,982031 | 0,978125 | 0,018750 |
| Perceptron | 0,998437 | 0,996875 | 0,006250 |
| Decision Tree | 0,996875 | 0,984375 | 0,017116 |

Accuracy er beregnet for de samme hyperparameterkombinasjonene
som ble valgt på grunnlag av Macro-F1.

### 7.3 Evaluering på testsettet

| Metrikk | Resultat |
|---|---:|
| Accuracy | 97,50 % |
| Macro-precision | 98,08 % |
| Macro-recall | 96,67 % |
| Macro-F1 | 97,30 % |
| Korrekt klassifiserte observasjoner | 78 av 80 |
| Feilklassifiserte observasjoner | 2 av 80 |

### 7.4 Sammenligning med baseline og kryssvalidering

| Metrikk | Baseline | Perceptron |
|---|---:|---:|
| CV accuracy | 62,50 % | 99,69 % |
| Test accuracy | 62,50 % | 97,50 % |
| CV Macro-F1 | 38,46 % | 99,67 % |
| Test Macro-F1 | 38,46 % | 97,30 % |

Baselinens testresultater er analytisk utledet fra testsettets
klassefordeling og modellens majority-class-strategi.

Perceptron oppnådde en test accuracy som var 35 prosentpoeng
høyere enn baseline. Forskjellen mellom gjennomsnittlig
CV accuracy og test accuracy var 2,19 prosentpoeng.

Forskjellen mellom gjennomsnittlig CV Macro-F1 og test Macro-F1
var 2,37 prosentpoeng.

De supplerende CV accuracy-resultatene ble generert utelukkende
fra treningsdataene, uten å gjenta den endelige testsettevalueringen
eller endre modellseleksjonen.

Resultatene gjelder det benyttede datasettet og forsøksoppsettet.
De skal ikke tolkes som dokumentasjon på klinisk anvendbarhet.

En mer omfattende analyse og drøfting av resultatene presenteres
i den tilhørende fagrapporten.


## 8. Testing og kvalitetssikring

Prosjektet benytter automatiserte enhets- og integrasjonstester, statisk typekontroll, linting og kodedekningsanalyse.

Testene er organisert etter produksjonsmodul og benytter et separat testdatasett. Felles fixtures er samlet i `conftest.py`.

### 8.1 Automatiserte tester

Kjør samtlige tester:

```bash
python -m pytest
```

Kjør en spesifikk testmodul:

```bash
python -m pytest tests/test_dataset_loader.py
```

Testmiljøet benytter `monkeypatch` for midlertidig tilpasning av modellkonfigurasjonen til det mindre testdatasettet. Produksjonskonfigurasjonen endres ikke.

Midlertidige filer og mapper håndteres gjennom pytest-fixturen `tmp_path`.

### 8.2 Kodedekning

Kjør testene med statement- og branch coverage:

```bash
python -m pytest \
    --cov=src \
    --cov-branch \
    --cov-report=term-missing \
    --cov-report=html
```

HTML-rapporten genereres i:

```text
htmlcov/index.html
```

### 8.3 Statisk typekontroll

Prosjektet benytter typeannotasjoner og statisk typekontroll gjennom mypy i strict mode.

```bash
mypy --strict .
```

### 8.4 Linting og formatering

Ruff benyttes til kontroll av kodestandard, importsortering og formatering.

```bash
ruff check .
ruff format --check .
```

### 8.5 Dokumenterte kvalitetssikringsresultater

| Kontroll | Resultat |
|---|---:|
| Testmoduler | 12 |
| Automatiserte testtilfeller | 231 |
| Beståtte tester | 231 |
| Feilede tester | 0 |
| Beståttandel | 100 % |
| Statements | 609 |
| Statements uten dekning | 8 |
| Branches | 74 |
| Delvis dekkede branches | 6 |
| Statement coverage | 98,69 % |
| Samlet kodedekning med branch coverage | 98 % |
| Mypy strict | Ingen feil i 43 kildefiler |
| Ruff linting | Ingen feil |
| Ruff formatering | Bestått |


### 8.6 Kodedekning per funksjonell modul

| Modul | Antall tester | Kodedekning |
|---|---:|---:|
| DatasetLoader | 18 | 100 % |
| DatasetSplitter | 6 | 89 % |
| DatasetAnalyzer | 21 | 100 % |
| DatasetCleaner | 56 | 94 % |
| DatasetPreprocessor | 21 | 100 % |
| ModelTrainer | 33 | 97 % |
| PreprocessingExperiment | 18 | 96 % |
| ModelEvaluator | 29 | 91 % |
| DatasetPlotter | 4 | 100 % |
| ModelPlotter | 3 | 100 % |
| ResultExporter | 5 | 100 % |
| TypeUtils | 17 | 100 % |
| **Totalt** | **231** | **98 %** |

Kodedekningen gjelder kildekoden under `src/`. Den dokumenterer
hvilke deler av implementasjonen som er kjørt gjennom testsuiten,
men er ikke alene en garanti for fravær av programvarefeil.


## 9. Reproduserbarhet

Prosjektet er utformet med mål om at forsøksoppsettet og resultatene skal kunne reproduseres.

Følgende tiltak er implementert:

- Fast random state.
- Stratifisert datasplitting.
- Stratifisert kryssvalidering.
- Sentralisert konfigurasjon.
- Versjonsfestede avhengigheter.
- Separat testdatasett.
- Automatisk resultateksport.
- Ett sentralt inngangspunkt.
- Automatiserte enhets- og integrasjonstester.

For å installere de registrerte pakkeversjonene fra utviklingsmiljøet:

```bash
uv pip sync requirements-lock.txt
```

Kjør deretter:

```bash
python main.py
```

Forskjeller mellom operativsystemer, maskinvare og bibliotekimplementasjoner kan påvirke numeriske resultater.

## 10. Avhengigheter

Prosjektet skiller mellom produksjonsavhengigheter og utviklingsavhengigheter.

### 10.1 Produksjonsavhengigheter

| Bibliotek | Versjon | Formål |
|---|---|---|
| NumPy | 2.5.5 | Numeriske operasjoner |
| pandas | 3.1.2 | Databehandling og analyse |
| scikit-learn | 1.10.0 | Maskinlæring |
| Matplotlib | 3.11.2 | Visualisering |

### 10.2 Utviklingsavhengigheter

| Bibliotek | Versjon | Formål |
|---|---|---|
| pytest | 9.2.0 | Automatisert testing |
| pytest-cov | 7.1.0 | Kodedekningsanalyse |
| mypy | 2.4.1 | Statisk typekontroll |
| Ruff | 0.17.7 | Linting og formatering |
| pandas-stubs | 3.1.2.261202 | Typeannotasjoner |
| scikit-learn-stubs | 0.0.3 | Typeannotasjoner |
| scipy-stubs | 1.18.1.1 | Typeannotasjoner |

### 10.3 Avhengighetsfiler

| Fil | Innhold |
|---|---|
| `requirements.txt` | Direkte produksjonsavhengigheter |
| `requirements-dev.txt` | Produksjons- og utviklingsavhengigheter |
| `requirements-lock.txt` | Registrerte versjoner av alle installerte pakker |

## 11. Begrensninger

Prosjektet er utviklet for akademiske formål og har flere metodiske begrensninger.

- Datasettet inneholder et begrenset antall observasjoner.
- Manglende verdier kan påvirke modellens prediksjoner.
- Imputering kan introdusere statistiske skjevheter.
- Modellseleksjon og preprocessing-sammenligning benytter samme kryssvalideringsoppsett.
- Resultatene er ikke validert mot et eksternt, uavhengig medisinsk datasett.
- Det er ikke gjennomført klinisk validering.
- Høy testdekning garanterer ikke at alle mulige feiltilstander er håndtert.

Modellene skal ikke benyttes som kliniske beslutningsstøtteverktøy.

## 12. Bruk av kunstig intelligens

Prosjektets arkitektur, programlogikk og hoveddelen av kildekoden er utviklet og implementert selvstendig av studenten.

ChatGPT fra OpenAI har blitt benyttet som faglig og teknisk støtte under utviklingsprosessen, hovedsakelig til:

- Faglige forklaringer og diskusjoner rundt metodevalg.
- Veiledning ved implementasjon og feilsøking.
- Utarbeidelse og kvalitetssikring av automatiserte tester.
- Veiledning innen statisk typekontroll, linting og kodedekningsanalyse.
- Strukturering og utarbeidelse av teknisk dokumentasjon, inkludert README.

KI-genererte forslag har blitt gjennomgått, vurdert og kontrollert av studenten før de er tatt i bruk. Samtlige dokumenterte forsøksresultater og testresultater er generert gjennom faktisk kjøring av prosjektets kildekode i studentens eget utviklingsmiljø.

Studenten står ansvarlig for den endelige implementasjonen, metodevalgene, resultatene og dokumentasjonen.

## 13. Referanser

1. UCI Machine Learning Repository. *Chronic Kidney Disease*. DOI: 10.24432/C5G020.
2. Scikit-learn. *User Guide and API Reference*. https://scikit-learn.org/stable/
3. pandas. *Documentation*. https://pandas.pydata.org/docs/
4. NumPy. *Documentation*. https://numpy.org/doc/
5. Matplotlib. *Documentation*. https://matplotlib.org/stable/
6. Pytest. *Documentation*. https://docs.pytest.org/
7. Mypy. *Documentation*. https://mypy.readthedocs.io/
8. Ruff. *Documentation*. https://docs.astral.sh/ruff/
9. UiT – Norges arktiske universitet. DTE-2602 – Introduksjon til maskinlæring og AI. Undervisningsmateriale og oppgavetekst for Graded Project 2, høst 2026.

---

Utviklet som en del av Graded Project 2 i DTE-2602 ved UiT – Norges arktiske universitet, høsten 2026.