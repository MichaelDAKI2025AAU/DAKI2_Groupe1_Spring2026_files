# SVM-mappen

Denne mappe indeholder den selvstændige SVM-løsning til PII-klassifikation baseret på `TF-IDF`, håndlavede features og `LinearSVC`.

Den aktuelle løsning er lavet som en værdibaseret klassifikator. Det betyder, at modellen trænes på enkelte annoterede værdier fra datasættet og ikke på hele tekstsekvenser.

## Overblik

Der er tre centrale kodefiler i den nuværende løsning:

- [svm_runner.py](svm_runner.py)  
  Hovedscriptet til normal træning, evaluering og lagring af modellen.

- [svm_gridsearch.py](svm_gridsearch.py)  
  Script til hyperparametersøgning.

- [pii_classifier.py](pii_classifier.py)  
  Inference-lag, regeloverstyring, tekstforbehandling og håndlavede features.

## Hvilke filer bruges nu

Følgende filer er en del af den aktuelle løsning:

- [svm_runner.py](svm_runner.py)
- [svm_gridsearch.py](svm_gridsearch.py)
- [pii_classifier.py](pii_classifier.py)
- [svm_pii_model.pkl](svm_pii_model.pkl)
- [svm_gridsearch_results.csv](svm_gridsearch_results.csv)
- [svm_gridsearch_best.json](svm_gridsearch_best.json)

## Hvilke filer bruges ikke længere

Følgende kodefil bruges ikke længere som del af den aktuelle løsning:

- [svm_pii_model+pre (1).py](<svm_pii_model+pre (1).py>)

Den fil er en ældre version fra før den nuværende struktur med `svm_runner.py` og `pii_classifier.py`. Den skal ikke bruges som entrypoint længere.

Følgende filer er artefakter og ikke en del af selve kodeflowet:

- [svm_test_model.pkl](svm_test_model.pkl)  
  Midlertidig testmodel fra verifikation.

- `__pycache__`  
  Automatisk genererede Python-cachefiler.

- [SVM resultat på fuldt datasæt.docx](<SVM resultat på fuldt datasæt.docx>)  
  Resultatdokument, ikke kode.

- `~$M resultat på fuldt datasæt.docx`  
  Midlertidig Word-låsefil, ikke kode.

## Formål med SVM-løsningen

SVM-delen er lavet for at kunne:

- træne en selvstændig model på annoterede PII-værdier
- gemme modellen som en `pkl`-fil
- køre prediction på enkeltværdier
- bruges som sammenligningsmodel og senere som del af en hybridmodel

## Data og input

Den aktuelle løsning bruger som standard datasættet:

- `../0000.parquet`

Der læses to kolonner:

- `source_text`
- `privacy`

`source_text` bruges kun til at filtrere rækker uden tekst.

`privacy` er den centrale kolonne for SVM-modellen. Her ligger annoteringerne, og det er herfra modellen udtrækker de `(label, value)`-par, der bliver til træningsdata.

## Understøttede labels

Den nuværende SVM træner på disse labels:

- `ACCOUNT_NUMBER`
- `API_KEY`
- `BANK_ACCOUNT_NUMBER`
- `COORDINATES`
- `CREDIT_CARD_CVV`
- `CREDIT_CARD_NUMBER`
- `CUSTOMER_ID`
- `DRIVER_LICENSE_NUMBER`
- `EMAIL`
- `EMPLOYEE_ID`
- `IBAN`
- `ID_CARD_NUMBER`
- `IPV4`
- `IPV6`
- `PASSPORT_NUMBER`
- `PASSWORD`
- `PHONE_NUMBER`
- `PIN_NUMBER`
- `ROUTING_NUMBER`
- `SSN`
- `STREET_ADDRESS`
- `SWIFT_CODE`
- `TAX_NUMBER`

Der anvendes også et label-map:

- `STREET -> STREET_ADDRESS`

## Metode

Metoden i SVM-løsningen består af seks trin.

### 1. Udtræk af annoterede værdier

Først læses parquet-filen. Derefter gennemgås `privacy`-kolonnen række for række.

For hver række:

- annotationslisten hentes ud
- hvert annotationselement kontrolleres
- `label` og `value` hentes
- label normaliseres via `LABEL_MAP`
- kun labels i `TARGET_LABELS` beholdes
- værdien renses med `clean_text`

Resultatet af dette trin er to parallelle lister:

- `values`
- `labels`

Hver observation i SVM-modellen er derfor en enkelt annoteret værdi, for eksempel en e-mail, et kontonummer eller en adresse.

### 2. Filtrering af sjældne klasser

Efter udtræk tælles antallet af forekomster per label.

Hvis en label har færre forekomster end `min_class_count`, fjernes den fra træningssættet. Standardværdien er:

- `min_class_count = 5`

Det er især vigtigt ved små samples. På små udsnit kan sjældne labels som `IPV4`, `IPV6`, `COORDINATES` eller `BANK_ACCOUNT_NUMBER` blive filtreret væk, selv om de findes i fuldt datasæt.

### 3. Train/test-split

De tilbageværende værdier deles i:

- træningsdata
- testdata

Den aktuelle opsætning bruger:

- `test_size = 0.1`
- `random_state = 42`

Split foretages stratificeret, så klassefordelingen i videst muligt omfang bevares i både træning og test.

### 4. Featurebygning

SVM-modellen bruger to featuretyper, som bagefter lægges sammen.

#### 4.1 TF-IDF-features

Der bruges tegnbaseret `TF-IDF` med:

- `analyzer = "char_wb"`
- `ngram_range = (2, 4)`
- `max_features = 80000`
- `sublinear_tf = True`

Tegn-n-grams er valgt, fordi PII ofte er stærkt formatdrevet. For eksempel ligner IP-adresser, IBAN, SSN, telefonnumre og kreditkortnumre ikke almindelige ord, men specifikke tegnmønstre.

#### 4.2 Håndlavede features

Ud over `TF-IDF` genereres en række simple strukturelle features i [pii_classifier.py](pii_classifier.py).

Disse features inkluderer blandt andet:

- længde
- andel cifre
- andel bogstaver
- andel mellemrum
- andel store bogstaver
- antal specialtegn
- andel hex-tegn
- Shannon-entropi
- tilstedeværelse af `@`, `+`, `:`, `-`, `.`, `/`
- mønstermatches for e-mail, IBAN, SWIFT, IPv4, IPv6 og SSN

Featurematricen består derfor af:

- `TF-IDF`-features
- håndlavede numeriske features

Disse kombineres med `hstack(...)`.

### 5. Selve modellen

Den faktiske klassifikator er:

- `LinearSVC`

Den trænes med:

- `C = 1.0`
- `class_weight = "balanced"`
- `dual = "auto"`
- `max_iter = 10000`

Efter træningen kalibreres modellen med:

- `CalibratedClassifierCV`

Kalibreringen bruges for at kunne returnere sandsynligheder ved prediction. Antallet af folds bestemmes automatisk ud fra den mindste klasse i træningssættet, men begrænses til mellem `2` og `3`.

### 6. Regelbaseret overstyring ved inference

Når modellen senere bruges til prediction, sker det gennem `PIIClassifier`.

Først bygges de samme features som under træning. Derefter giver modellen sandsynligheder for alle labels.

Men før SVM-resultatet returneres, tjekkes værdien mod et sæt regex-regler. Hvis formatet er entydigt, får reglen lov til at overstyre SVM’en.

Der er i øjeblikket regler for:

- `COORDINATES`
- `EMAIL`
- `IBAN`
- `IPV4`
- `IPV6`
- `SSN`
- `SWIFT_CODE`

Hvis en regel matcher:

- `label` sættes direkte fra reglen
- `confidence = 1.0`
- `source = "rule"`

Ellers returneres modellens bedste label med:

- `confidence` fra den kalibrerede SVM
- `source = "svm"`

## Rækkefølge i kodeflowet

Den præcise rækkefølge i den aktuelle løsning er denne.

### Ved normal træning med `svm_runner.py`

1. `parse_args()` læser argumenter.
2. `load_training_pairs()` læser parquet og udtrækker `(label, value)`-par.
3. `filter_rare_classes()` fjerner labels med for få forekomster.
4. `train_model()` splitter data i træning og test.
5. `build_feature_matrix()` bygger `TF-IDF` og håndlavede features.
6. `LinearSVC` trænes.
7. `CalibratedClassifierCV` kalibrerer modellen.
8. `classification_report(...)` beregnes på testdatasættet.
9. `save_model()` gemmer modellen som `pkl`.
10. `run_demo()` tester modellen på håndvalgte eksempelværdier.

### Ved prediction fra en gemt model

1. Den gemte `pkl` indlæses.
2. `PIIClassifier.predict(...)` modtager en eller flere tekster.
3. `clean_text(...)` renser input.
4. `TF-IDF`-features og håndlavede features bygges.
5. Den kalibrerede model estimerer sandsynligheder.
6. Regex-regler kontrolleres.
7. Enten returneres et regelmatch eller SVM’ens bedste label.

### Ved gridsearch med `svm_gridsearch.py`

1. Parquet-data læses med samme logik som i `svm_runner.py`.
2. Sjældne klasser filtreres væk.
3. Data deles i et udviklingssæt og et hold-out test-sæt.
4. En parametergrid genereres.
5. Hver konfiguration evalueres med `StratifiedKFold`.
6. Resultater gemmes i CSV og JSON.
7. Den bedste model kan derefter gen-trænes og gemmes.

## Aktuel fast konfiguration

Den nuværende version af [svm_runner.py](svm_runner.py) er låst til denne konfiguration:

- `C = 1.0`
- `ngram_range = (2, 4)`
- `max_features = 80000`
- `sublinear_tf = True`
- `max_iter = 10000`

Det betyder, at `svm_runner.py` ikke længere laver intern søgning efter den bedste `C`. Hvis der ønskes andre hyperparametre, skal man bruge `svm_gridsearch.py` eller ændre de faste konstanter i runneren.

## Gridsearch-metode

[svm_gridsearch.py](svm_gridsearch.py) bruges til at afsøge alternative hyperparametre.

Der søges over:

- `C = [0.1, 1.0, 10.0]`
- `ngram_range = [(2, 4), (2, 5), (3, 5)]`
- `max_features = [40000, 80000, 120000]`
- `sublinear_tf = [True, False]`

Det giver:

- `3 × 3 × 3 × 2 = 54` konfigurationer

For hver konfiguration:

- bygges en ny `TF-IDF`
- trænes en `LinearSVC`
- evalueres modellen med `StratifiedKFold`
- måles `macro_f1`
- måles `weighted_f1`
- registreres runtime og convergence warnings

Gridsearchen bruger ikke `CalibratedClassifierCV` under selve søgningen. Kalibrering bruges først bagefter, hvis den bedste model skal genoptrænes og gemmes.

## Brug

Alle kommandoer nedenfor køres fra projektroden.

### Træn standardmodellen

```powershell
python svm\svm_runner.py
```

### Hurtig smoke-test

```powershell
python svm\svm_runner.py --max-rows 500 --skip-save --skip-demo
```

### Træn på et begrænset sample

```powershell
python svm\svm_runner.py --max-rows 5000
```

### Gem modellen på en anden sti

```powershell
python svm\svm_runner.py --model-output-path svm\min_model.pkl
```

### Kør gridsearch

```powershell
python svm\svm_gridsearch.py
```

### Gem bedste model efter gridsearch

```powershell
python svm\svm_gridsearch.py --save-best-model
```

## Argumenter i `svm_runner.py`

- `--parquet-path`  
  Inputdatasæt.

- `--model-output-path`  
  Outputsti til model-`pkl`.

- `--max-rows`  
  Maksimalt antal rækker fra parquet.

- `--sample-mode`  
  `random` eller `head`.

- `--test-size`  
  Andel af data til test.

- `--random-state`  
  Seed til sampling og split.

- `--min-class-count`  
  Mindste antal forekomster pr. label for at blive bevaret.

- `--examples`  
  Antal demo-prediktioner.

- `--skip-save`  
  Undlad at gemme model.

- `--skip-demo`  
  Undlad demo-prediktioner.

## Argumenter i `svm_gridsearch.py`

- `--parquet-path`  
  Inputdatasæt.

- `--model-output-path`  
  Outputsti til bedste model, hvis den gemmes.

- `--results-csv`  
  CSV med alle gridsearch-resultater.

- `--best-json`  
  JSON med bedste fundne konfiguration.

- `--max-rows`  
  Maksimalt antal rækker brugt i søgningen.

- `--sample-mode`  
  `random` eller `head`.

- `--test-size`  
  Størrelse på hold-out test-sæt.

- `--random-state`  
  Seed til sampling og split.

- `--min-class-count`  
  Mindste klassestørrelse.

- `--cv-folds`  
  Antal CV-folds i gridsearch.

- `--save-best-model`  
  Gen-træn og gem den bedste model.

- `--skip-test-report`  
  Spring slutrapporten på hold-out test-sættet over.

## Outputformat fra modellen

`PIIClassifier.predict(...)` returnerer en liste af ordbøger.

Eksempel:

```python
[
    {
        "label": "EMAIL",
        "confidence": 1.0,
        "source": "rule"
    }
]
```

Felterne betyder:

- `label`  
  Den forudsagte klasse.

- `confidence`  
  Sandsynlighed eller regelsikkerhed.

- `source`  
  `"rule"` hvis regex-regel matchede, ellers `"svm"`.

## Eksempel på brug i Python

```python
import pickle
import sys

sys.path.insert(0, r"svm")

with open(r"svm/svm_pii_model.pkl", "rb") as f:
    model = pickle.load(f)

predictions = model.predict([
    "user@example.com",
    "+45 12 34 56 78",
    "123-45-6789",
])

print(predictions)
```

## Kendte begrænsninger

- Modellen er ikke en sekvensmodel.
- Den klassificerer enkeltværdier og ikke spans i hele tekster.
- Sjældne labels kan blive filtreret væk ved små samples.
- `LinearSVC` kan stadig ramme iterationsloftet.
- Regeloverstyring kan skjule, hvad SVM’en alene ville have forudsagt på meget entydige formater.

## Hvad man skal bruge hvornår

Brug [svm_runner.py](svm_runner.py), når målet er:

- at træne den aktuelle faste model
- at få en `pkl`-fil
- at køre normal evaluering

Brug [svm_gridsearch.py](svm_gridsearch.py), når målet er:

- at undersøge andre hyperparametre
- at sammenligne flere SVM-konfigurationer
- at vælge en ny fast modelkonfiguration

Brug [pii_classifier.py](pii_classifier.py), når målet er:

- at ændre inference-logik
- at ændre regex-regler
- at ændre håndlavede features
