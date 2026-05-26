# Koder til P2-aflevering

Denne mappe samler den kode, de modeller, de vigtigste resultater og de vaerktoejer, som er relevante for P2-rapporten. Materialet er ryddet op, saa det er lettere at navigere i end den oprindelige projektmappe, men det er stadig gjort saa koerbart som muligt uden at hente aktive kodefiler fra andre steder i projektet.

README'en her fungerer som den samlede indgang til afleveringsmappen. Den indeholder baade en overordnet forklaring af strukturen og en konkret filoversigt, hvor alle filer i mappen er beskrevet.

## Formaal

Formaalet med mappen er at samle:

- CRF5-kode til lokal koersel og HPC-koersel
- SVM-kode til lokal koersel og HPC-koersel
- hybrid-inferens, hvor regex, CRF og SVM bruges sammen
- preprocessingscripts og analysetools, som understoetter rapportens metode
- de vigtigste resultatfiler, modelartefakter og rapportnaere outputs

Mappen er derfor ikke et rent kode-only repo. Den indeholder ogsaa de data- og modelfiler, som er noedvendige for at koere de centrale scripts.

## Overordnet struktur

- `data/`
  Faelles datamappe. Her ligger `0000.parquet`, som de centrale CRF- og SVM-scripts laeser. Hvis lokale Nemotron-parquetfiler bruges, boer de ogsaa placeres her.

- `crf/`
  CRF5-delen af projektet med baade lokal Windows-pipeline, HPC-pipeline og udvalgte resultatmapper.

- `svm/`
  SVM-delen af projektet opdelt i lokal `standalone/`, HPC-version under `hpc_pipeline/` og gemte resultater under `results/`.

- `hybrid/`
  Samlet inferens- og evalueringsbundle. Her ligger `predict_all_models.py`, modelartefakter, en lille GUI og Nemotron-relaterede evalueringsoutputs.

- `preprocessing/`
  Scripts til preprocessering, annotation parsing, tekstnormalisering og relaterede datahjaelpere.

- `report_tools/`
  Scripts og gemte outputs til tabeller og oversigter, som er relevante for rapportmaterialet.

## Data og stier

En bevidst oprydning i afleveringsmappen er, at `0000.parquet` nu kun findes eet sted:

- `data/0000.parquet`

De vigtigste kodefiler er rettet, saa de peger relativt til denne placering i stedet for at have lokale kopier i hver undermappe. Det reducerer dubletter og mindsker risikoen for, at forskellige dele af projektet kommer til at koere paa forskellige datasetkopier.

De aktive kodefiler er ogsaa rettet, saa de ikke er bundet til haarde projektstier paa din maskine. Der kan stadig forekomme gamle absolutte stier inde i historiske resultat-`json`-filer, men det er metadata fra tidligere runs og ikke aktive sti-afhaengigheder under koersel.

## Installation

De vigtigste Python-pakker staar i `requirements.txt`.

Installer dem saadan:

```bash
python -m pip install -r requirements.txt
```

Node er kun relevant for dele af `report_tools/`, hvor `.mjs`-scripts bruges.

GUI-scriptet under `hybrid/gui/` kraever desuden `PyQt5`. Det er ikke pin'et i den nuvaerende `requirements.txt`, saa det skal installeres separat, hvis GUI'en skal koeres.

## Typiske koersler

### Hybrid inferens

```bash
cd hybrid
python predict_all_models.py "test@example.com"
```

```bash
cd hybrid
python predict_all_models.py --json "test@example.com"
```

### Hybrid GUI

```bash
cd hybrid/gui
python GUI_NEW_MODEL.py
```

### Regex-tests

```bash
cd hybrid/regex_tests
python REGEX-Email-test.py --text "test@example.com"
```

```bash
cd hybrid/regex_tests
python REGEX-test-target-labels.py
```

### Lokal CRF5

```bash
cd crf/windows_baerbar
python CRF_5edition.py
```

```bash
cd crf/windows_baerbar
python CRF_5edition_gridsearch.py
```

### HPC-CRF5

```bash
cd crf/linux_supercomputer
python CRF_5edition_hpc.py
```

```bash
cd crf/linux_supercomputer
python CRF_5edition_gridsearch_hpc.py
```

### Lokal SVM

```bash
cd svm/standalone
python svm_runner.py
```

```bash
cd svm/standalone
python svm_gridsearch.py
```

### HPC-SVM

```bash
cd svm/hpc_pipeline
python svm_pii_model+pre.py
```

## Filoversigt

### Rodniveau

- `.gitignore`: Git-undtagelser for caches, virtuelle miljoeer og genererede outputmapper.
- `README.md`: overordnet dokumentation for afleveringsmappen samt filoversigt.
- `requirements.txt`: pinned liste over Python-afhaengigheder med versionsnumre.

### `data/`

- `data/0000.parquet`: faelles hoveddatasæt, som CRF- og SVM-pipelines laeser ved traening og evaluering.

### `crf/`

- `crf/README.md`: separat forklaring af CRF-strukturen, forskellen mellem lokal og HPC-version og hvilke CRF-resultatmapper der er bevaret.

#### `crf/windows_baerbar/`

- `crf/windows_baerbar/CRF_5edition.py`: entrypoint til lokal Windows-koersel af CRF5-pipelinen.
- `crf/windows_baerbar/CRF_5edition_gridsearch.py`: entrypoint til lokal gridsearch for CRF5.

#### `crf/windows_baerbar/crf5_pipeline/`

- `crf/windows_baerbar/crf5_pipeline/__init__.py`: markerer mappen som Python-pakke.
- `crf/windows_baerbar/crf5_pipeline/crf5_config.py`: lokal konfiguration, standardparametre og sti til det faelles datasæt.
- `crf/windows_baerbar/crf5_pipeline/crf5_dataset.py`: opbygning af CRF-datasæt, normalisering, tokenisering og annotation alignment.
- `crf/windows_baerbar/crf5_pipeline/crf5_gridsearch.py`: lokal gridsearch-logik for CRF5.
- `crf/windows_baerbar/crf5_pipeline/crf5_gridsearch_shared.py`: delt gridsearch-hjaelpelogik for lokal CRF5.
- `crf/windows_baerbar/crf5_pipeline/crf5_metrics.py`: beregning af token- og entity-metrics for CRF5.
- `crf/windows_baerbar/crf5_pipeline/crf5_reporting.py`: generering af rapportdata og opsamling af resultater fra CRF-koersler.
- `crf/windows_baerbar/crf5_pipeline/crf5_runner.py`: samlet runner til lokal CRF-traening/evaluering.
- `crf/windows_baerbar/crf5_pipeline/crf5_training.py`: modeltraening for lokal CRF5.
- `crf/windows_baerbar/crf5_pipeline/crf5_validation.py`: valideringslogik og split-relaterede checks for lokal CRF5.

#### `crf/linux_supercomputer/`

- `crf/linux_supercomputer/CRF_5edition_hpc.py`: entrypoint til HPC-koersel af CRF5.
- `crf/linux_supercomputer/CRF_5edition_gridsearch_hpc.py`: entrypoint til HPC-gridsearch for CRF5.

#### `crf/linux_supercomputer/crf5_sc_pipeline/`

- `crf/linux_supercomputer/crf5_sc_pipeline/__init__.py`: markerer HPC-pipelinen som Python-pakke.
- `crf/linux_supercomputer/crf5_sc_pipeline/crf5_config.py`: HPC-konfiguration, standardparametre og sti til det faelles datasæt.
- `crf/linux_supercomputer/crf5_sc_pipeline/crf5_dataset.py`: datasætbygning og annotation alignment til HPC-varianten.
- `crf/linux_supercomputer/crf5_sc_pipeline/crf5_gridsearch_hpc.py`: HPC-gridsearch-logik for CRF5.
- `crf/linux_supercomputer/crf5_sc_pipeline/crf5_metrics.py`: metricberegning for HPC-varianten.
- `crf/linux_supercomputer/crf5_sc_pipeline/crf5_reporting.py`: output- og rapportopsamling for HPC-koersler.
- `crf/linux_supercomputer/crf5_sc_pipeline/crf5_runner_hpc.py`: HPC-runner til traening, evaluering og outputstruktur.
- `crf/linux_supercomputer/crf5_sc_pipeline/crf5_training.py`: modeltraening for HPC-CRF5.
- `crf/linux_supercomputer/crf5_sc_pipeline/crf5_validation.py`: valideringslogik og koerselschecks for HPC-CRF5.

#### `crf/linux_supercomputer/resultater_hpc/01_fuldt_datasaet_23_labels/`

- `crf/linux_supercomputer/resultater_hpc/01_fuldt_datasaet_23_labels/crf_pii_model_v5.pkl`: gemt CRF5-model fra den fulde 23-label HPC-koersel.
- `crf/linux_supercomputer/resultater_hpc/01_fuldt_datasaet_23_labels/crf5_training_run_meta.json`: metadata om den fulde 23-label HPC-koersel.
- `crf/linux_supercomputer/resultater_hpc/01_fuldt_datasaet_23_labels/crf5_results_summary.csv`: opsummerede resultater fra den fulde 23-label HPC-koersel.

#### `crf/linux_supercomputer/resultater_hpc/02_150k_rows_23_labels/`

- `crf/linux_supercomputer/resultater_hpc/02_150k_rows_23_labels/crf_pii_model_v5.pkl`: gemt CRF5-model fra 150k-rows 23-label koerslen.
- `crf/linux_supercomputer/resultater_hpc/02_150k_rows_23_labels/crf5_training_run_meta.json`: metadata om 150k-rows 23-label HPC-koerslen.
- `crf/linux_supercomputer/resultater_hpc/02_150k_rows_23_labels/crf5_results_summary.csv`: opsummerede resultater fra 150k-rows 23-label HPC-koerslen.

#### `crf/linux_supercomputer/resultater_hpc/03_150k_rows_all_labels_render/`

- `crf/linux_supercomputer/resultater_hpc/03_150k_rows_all_labels_render/crf_pii_model_v5.pkl`: gemt CRF5-model fra 150k-rows all-labels koerslen.
- `crf/linux_supercomputer/resultater_hpc/03_150k_rows_all_labels_render/crf5_training_run_meta.json`: metadata om 150k-rows all-labels koerslen.
- `crf/linux_supercomputer/resultater_hpc/03_150k_rows_all_labels_render/crf5_results_summary.csv`: CSV-opsummering af 150k-rows all-labels koerslen.
- `crf/linux_supercomputer/resultater_hpc/03_150k_rows_all_labels_render/crf5_results_summary_150k_rows_all_labels.xlsx`: Excel-version af den samme resultatsammenfatning.
- `crf/linux_supercomputer/resultater_hpc/03_150k_rows_all_labels_render/crf5_results_summary_150k_rows_all_labels.docx`: Word-version af resultatsammenfatningen til rapportbrug.

### `hybrid/`

- `hybrid/README.txt`: kort brugsvejledning til hybrid-bundlen.
- `hybrid/Regex_importer.py`: regex-baserede PII-moenstre og simple regex-predictions.
- `hybrid/predict_all_models.py`: hovedscript til samlet inferens med regex, CRF og SVM.
- `hybrid/crf_pii_model_v5.pkl`: CRF-model, som hybrid-inferens bruger direkte.
- `hybrid/build_balanced_nemotron_subset.py`: bygger et mere balanceret Nemotron-delmængdedatasæt til analyse.
- `hybrid/evaluate_nemotron_overlap.py`: baseline-evaluering af hybridmodellen paa overlappende Nemotron-labels.
- `hybrid/evaluate_nemotron_overlap_no_regex.py`: variant af evalueringen, hvor regex-komponenten er deaktiveret.
- `hybrid/evaluate_nemotron_overlap_no_regex_scoring.py`: evaluering, hvor regex beholdes som kilde men ikke taeller i scoring.
- `hybrid/evaluate_nemotron_overlap_regex_selected.py`: evaluering, hvor regex kun bruges paa udvalgte labels.
- `hybrid/extract_nemotron_failure_examples.py`: udtraekker illustrative fejltilfaelde fra Nemotron-evalueringen.

#### `hybrid/gui/`

- `hybrid/gui/GUI_NEW_MODEL.py`: PyQt5-baseret desktop-GUI, der loader hybridens CRF- og SVM-modeller ved opstart og lader dig indsÃ¦tte tekst, se fundne spans og sammenligne regex-, CRF-, SVM- og samlet score i et simpelt vindue.

#### `hybrid/regex_tests/`

- `hybrid/regex_tests/REGEX-Email-test.py`: lille interaktivt CLI-script til at scanne en enkelt tekst med de lokale regex-moentre og udskrive fundne labels og vaerdier. Bruges som hurtig manuel sanity check af regex-delen.
- `hybrid/regex_tests/REGEX-test-target-labels.py`: standalone evalueringsscript, der laeser et parquet-datasÃ¦t, sammenholder regex-fund mod `privacy`-ground truth og udskriver precision, recall og F1 per label. Scriptet peger som standard paa `data/0000.parquet`, men kan faa en alternativ sti via `--data-path`.

#### `hybrid/crf5_pipeline/`

- `hybrid/crf5_pipeline/__init__.py`: markerer hybridens CRF-hjaelpekode som Python-pakke.
- `hybrid/crf5_pipeline/crf5_config.py`: minimal CRF-konfiguration til hybrid-inferens.
- `hybrid/crf5_pipeline/crf5_dataset.py`: feature- og datasæthjaelpere, der bruges af hybridens CRF-del.
- `hybrid/crf5_pipeline/crf5_metrics.py`: metric- og entity-hjaelpere, der bruges ved hybrid evaluering.

#### `hybrid/svm/SVM_supercomputer/`

- `hybrid/svm/SVM_supercomputer/pii_classifier.py`: SVM-klassifikator, som hybrid-inferensen loader under prediction.

#### `hybrid/svm/SVM_supercomputer/svm_hybrid_hpc_20260511_132650/`

- `hybrid/svm/SVM_supercomputer/svm_hybrid_hpc_20260511_132650/svm_pii_classifier.pkl`: gemt hybrid-SVM-model, som bruges direkte af `predict_all_models.py`.

#### `hybrid/outputs/nemotron_overlap_eval/`

- `hybrid/outputs/nemotron_overlap_eval/nemotron_best_model_per_label.png`: figur med bedste model per label.
- `hybrid/outputs/nemotron_overlap_eval/nemotron_best_model_per_label_full_snapshot.png`: snapshot-version af bedste-model-figuren.
- `hybrid/outputs/nemotron_overlap_eval/nemotron_f1_heatmap.png`: heatmap over F1-score per label og model.
- `hybrid/outputs/nemotron_overlap_eval/nemotron_f1_heatmap_full_snapshot.png`: snapshot-version af F1-heatmappet.
- `hybrid/outputs/nemotron_overlap_eval/nemotron_failure_examples_all_labels.json`: fejlcases for alle evaluerede labels i JSON-format.
- `hybrid/outputs/nemotron_overlap_eval/nemotron_failure_examples_all_labels.md`: fejlcases for alle evaluerede labels i Markdown-format.
- `hybrid/outputs/nemotron_overlap_eval/nemotron_failure_examples_all_labels_merged.json`: samlet og merge't version af fejlcases i JSON-format.
- `hybrid/outputs/nemotron_overlap_eval/nemotron_failure_examples_all_labels_merged.md`: samlet og merge't version af fejlcases i Markdown-format.
- `hybrid/outputs/nemotron_overlap_eval/nemotron_failure_examples_all_models_fail.json`: cases hvor alle modeller fejler i JSON-format.
- `hybrid/outputs/nemotron_overlap_eval/nemotron_failure_examples_all_models_fail.md`: cases hvor alle modeller fejler i Markdown-format.
- `hybrid/outputs/nemotron_overlap_eval/nemotron_failure_examples_ipv4.json`: fejlcases afgraenset til IPV4 i JSON-format.
- `hybrid/outputs/nemotron_overlap_eval/nemotron_failure_examples_ipv4.md`: fejlcases afgraenset til IPV4 i Markdown-format.
- `hybrid/outputs/nemotron_overlap_eval/nemotron_model_overlap.png`: figur over overlap mellem modelprediktioner.
- `hybrid/outputs/nemotron_overlap_eval/nemotron_overall_scores.png`: samlet scorefigur paa evalueringssaettet.
- `hybrid/outputs/nemotron_overlap_eval/nemotron_overall_scores_full_snapshot.png`: snapshot-version af samlet scorefigur.
- `hybrid/outputs/nemotron_overlap_eval/nemotron_overlap_best_model_per_label.csv`: CSV med bedste model per label.
- `hybrid/outputs/nemotron_overlap_eval/nemotron_overlap_best_model_per_label_full_snapshot.csv`: snapshot-CSV for bedste model per label.
- `hybrid/outputs/nemotron_overlap_eval/nemotron_overlap_metrics.json`: samlet maskinlaesbar metrics-fil for denne evaluering.
- `hybrid/outputs/nemotron_overlap_eval/nemotron_overlap_model_overlap.csv`: CSV med overlap mellem modellerne.
- `hybrid/outputs/nemotron_overlap_eval/nemotron_overlap_per_label.csv`: CSV med metrics per label.
- `hybrid/outputs/nemotron_overlap_eval/nemotron_overlap_summary.csv`: kort resultatsummary for evalueringen.
- `hybrid/outputs/nemotron_overlap_eval/nemotron_overlap_summary_full_snapshot.csv`: snapshot-version af resultatsummary.
- `hybrid/outputs/nemotron_overlap_eval/nemotron_overlap_wrong_label_counts.csv`: CSV med antal forkerte labeltildelinger.
- `hybrid/outputs/nemotron_overlap_eval/nemotron_wrong_label_heatmap.png`: heatmap over forkerte labels.

#### `hybrid/outputs/nemotron_overlap_eval_no_regex/`

- `hybrid/outputs/nemotron_overlap_eval_no_regex/nemotron_best_model_per_label.png`: bedste model per label uden regex.
- `hybrid/outputs/nemotron_overlap_eval_no_regex/nemotron_f1_heatmap.png`: F1-heatmap uden regex.
- `hybrid/outputs/nemotron_overlap_eval_no_regex/nemotron_model_overlap.png`: overlapfigur uden regex.
- `hybrid/outputs/nemotron_overlap_eval_no_regex/nemotron_overall_scores.png`: samlet scorefigur uden regex.
- `hybrid/outputs/nemotron_overlap_eval_no_regex/nemotron_overlap_best_model_per_label.csv`: CSV med bedste model per label uden regex.
- `hybrid/outputs/nemotron_overlap_eval_no_regex/nemotron_overlap_metrics.json`: metrics-fil uden regex.
- `hybrid/outputs/nemotron_overlap_eval_no_regex/nemotron_overlap_model_overlap.csv`: model-overlap i CSV uden regex.
- `hybrid/outputs/nemotron_overlap_eval_no_regex/nemotron_overlap_per_label.csv`: metrics per label uden regex.
- `hybrid/outputs/nemotron_overlap_eval_no_regex/nemotron_overlap_summary.csv`: kort summary uden regex.
- `hybrid/outputs/nemotron_overlap_eval_no_regex/nemotron_overlap_wrong_label_counts.csv`: wrong-label counts uden regex.
- `hybrid/outputs/nemotron_overlap_eval_no_regex/nemotron_wrong_label_heatmap.png`: wrong-label-heatmap uden regex.

#### `hybrid/outputs/nemotron_overlap_eval_no_regex_scoring/`

- `hybrid/outputs/nemotron_overlap_eval_no_regex_scoring/nemotron_best_model_per_label.png`: bedste model per label, hvor regex ikke taeller i scoring.
- `hybrid/outputs/nemotron_overlap_eval_no_regex_scoring/nemotron_f1_heatmap.png`: F1-heatmap for no-regex-scoring varianten.
- `hybrid/outputs/nemotron_overlap_eval_no_regex_scoring/nemotron_model_overlap.png`: overlapfigur for no-regex-scoring varianten.
- `hybrid/outputs/nemotron_overlap_eval_no_regex_scoring/nemotron_overall_scores.png`: samlet scorefigur for no-regex-scoring varianten.
- `hybrid/outputs/nemotron_overlap_eval_no_regex_scoring/nemotron_overlap_best_model_per_label.csv`: CSV med bedste model per label for no-regex-scoring varianten.
- `hybrid/outputs/nemotron_overlap_eval_no_regex_scoring/nemotron_overlap_metrics.json`: metrics-fil for no-regex-scoring varianten.
- `hybrid/outputs/nemotron_overlap_eval_no_regex_scoring/nemotron_overlap_model_overlap.csv`: model-overlap i CSV for no-regex-scoring varianten.
- `hybrid/outputs/nemotron_overlap_eval_no_regex_scoring/nemotron_overlap_per_label.csv`: metrics per label for no-regex-scoring varianten.
- `hybrid/outputs/nemotron_overlap_eval_no_regex_scoring/nemotron_overlap_summary.csv`: kort summary for no-regex-scoring varianten.
- `hybrid/outputs/nemotron_overlap_eval_no_regex_scoring/nemotron_overlap_wrong_label_counts.csv`: wrong-label counts for no-regex-scoring varianten.
- `hybrid/outputs/nemotron_overlap_eval_no_regex_scoring/nemotron_wrong_label_heatmap.png`: wrong-label-heatmap for no-regex-scoring varianten.

#### `hybrid/outputs/nemotron_overlap_eval_regex_selected/`

- `hybrid/outputs/nemotron_overlap_eval_regex_selected/nemotron_best_model_per_label.png`: bedste model per label, hvor regex kun bruges paa udvalgte labels.
- `hybrid/outputs/nemotron_overlap_eval_regex_selected/nemotron_f1_heatmap.png`: F1-heatmap for regex-selected varianten.
- `hybrid/outputs/nemotron_overlap_eval_regex_selected/nemotron_model_overlap.png`: overlapfigur for regex-selected varianten.
- `hybrid/outputs/nemotron_overlap_eval_regex_selected/nemotron_overall_scores.png`: samlet scorefigur for regex-selected varianten.
- `hybrid/outputs/nemotron_overlap_eval_regex_selected/nemotron_overlap_best_model_per_label.csv`: CSV med bedste model per label for regex-selected varianten.
- `hybrid/outputs/nemotron_overlap_eval_regex_selected/nemotron_overlap_metrics.json`: metrics-fil for regex-selected varianten.
- `hybrid/outputs/nemotron_overlap_eval_regex_selected/nemotron_overlap_model_overlap.csv`: model-overlap i CSV for regex-selected varianten.
- `hybrid/outputs/nemotron_overlap_eval_regex_selected/nemotron_overlap_per_label.csv`: metrics per label for regex-selected varianten.
- `hybrid/outputs/nemotron_overlap_eval_regex_selected/nemotron_overlap_summary.csv`: kort summary for regex-selected varianten.
- `hybrid/outputs/nemotron_overlap_eval_regex_selected/nemotron_overlap_wrong_label_counts.csv`: wrong-label counts for regex-selected varianten.
- `hybrid/outputs/nemotron_overlap_eval_regex_selected/nemotron_wrong_label_heatmap.png`: wrong-label-heatmap for regex-selected varianten.

### `preprocessing/`

- `preprocessing/preprocessing.py`: hovedscript til preprocessering, normalisering og annotation parsing.
- `preprocessing/preprocessing2.py`: alternativ eller videreudviklet preprocesseringsvariant.
- `preprocessing/inspect_nemotron_pii_labels.py`: lille hjaelper til at inspicere og udskrive de labels, der findes i Nemotron-datasættet.

### `report_tools/`

- `report_tools/build_model_label_overview.mjs`: bygger modeloversigt per label ud fra CRF- og SVM-resultater.
- `report_tools/build_model_label_overview_docx.py`: bygger en Word-version af modeloversigten per label.
- `report_tools/build_regex_crf_results.mjs`: bygger regnearksoutput og previews for REGEX- og CRF-resultater.

#### `report_tools/outputs/model_label_overview/`

- `report_tools/outputs/model_label_overview/model_label_overview.csv`: CSV med samlet modeloversigt per label.
- `report_tools/outputs/model_label_overview/model_label_overview.docx`: Word-version af modeloversigten.
- `report_tools/outputs/model_label_overview/model_label_overview.md`: Markdown-version af modeloversigten.

#### `report_tools/outputs/regex_crf_results/`

- `report_tools/outputs/regex_crf_results/crf_results_preview.png`: billedpreview af CRF-resultatarket.
- `report_tools/outputs/regex_crf_results/regex_crf_results.xlsx`: samlet Excel-fil med REGEX- og CRF-resultater.
- `report_tools/outputs/regex_crf_results/regex_results_preview.png`: billedpreview af REGEX-resultatarket.

### `svm/`

- `svm/README.md`: kort forklaring af SVM-strukturen i afleveringsmappen.

#### `svm/standalone/`

- `svm/standalone/README.md`: lokal README for standalone-SVM-delen.
- `svm/standalone/pii_classifier.py`: klassifikatorobjekt og featurehjaelpere til den lokale SVM-model.
- `svm/standalone/svm_gridsearch.py`: gridsearch for lokal SVM.
- `svm/standalone/svm_gridsearch_best.json`: bedste fundne hyperparametre fra gridsearch.
- `svm/standalone/svm_gridsearch_results.csv`: alle eller udvalgte gridsearch-resultater i CSV-format.
- `svm/standalone/svm_pii_model.pkl`: gemt lokal SVM-model.
- `svm/standalone/svm_runner.py`: entrypoint til lokal SVM-traening, evaluering og eventuelt modelgemning.

#### `svm/hpc_pipeline/`

- `svm/hpc_pipeline/pii_classifier.py`: klassifikatorobjekt til HPC-SVM-delen.
- `svm/hpc_pipeline/svm_pii_model+pre.py`: entrypoint til HPC-SVM-koersel.

#### `svm/hpc_pipeline/svm_sc_pipeline/`

- `svm/hpc_pipeline/svm_sc_pipeline/__init__.py`: markerer HPC-SVM-pipelinen som Python-pakke.
- `svm/hpc_pipeline/svm_sc_pipeline/svm_config.py`: konfiguration, standardparametre og datasætsti til HPC-SVM.
- `svm/hpc_pipeline/svm_sc_pipeline/svm_dataset.py`: dataloading, filtrering og datasætforberedelse til HPC-SVM.
- `svm/hpc_pipeline/svm_sc_pipeline/svm_runner_hpc.py`: runner til HPC-SVM-traening, evaluering og outputstruktur.
- `svm/hpc_pipeline/svm_sc_pipeline/svm_training.py`: selve traeningslogikken for HPC-SVM.

#### `svm/results/svm_hybrid_hpc_20260511_132650/`

- `svm/results/svm_hybrid_hpc_20260511_132650/svm_pii_classifier.pkl`: gemt hybrid-SVM-model fra denne koersel.
- `svm/results/svm_hybrid_hpc_20260511_132650/svm_results_summary.csv`: opsummerede resultater fra hybrid-SVM-koerslen.
- `svm/results/svm_hybrid_hpc_20260511_132650/svm_training_run_meta.json`: metadata om hybrid-SVM-koerslen.

## Praktiske bemaerkninger

- `*.pkl`- og `*.parquet`-filer er bevidst beholdt, fordi mappen skulle vaere koerbar.
- `report_tools/` indeholder Node-scripts, som forudsaetter et Node-miljoe. `build_regex_crf_results.mjs` bruger desuden `@oai/artifact-tool`.
- Historiske metadatafiler kan stadig indeholde gamle absolutte stier som tekstindhold, men de aktive kodefiler er rettet til relative stier, hvor det var relevant for koersel.
- Hvis mappen skal uploades til git, boer du stadig overveje, om alle store binarfiler skal ligge direkte i repoet. Den nuvaerende struktur er valgt ud fra kravet om, at mappen skulle vaere koerbar.
