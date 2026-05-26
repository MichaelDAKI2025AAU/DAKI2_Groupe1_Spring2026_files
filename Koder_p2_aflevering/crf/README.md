# CRF5-pipelines til aflevering

Denne mappe samler de to aktive CRF5-pipelines, som boer med i afleveringsrepoet:

- `windows_baerbar/`: lokal pipeline, struktureret omkring `CRF_5edition.py` og `crf5_pipeline/`.
- `linux_supercomputer/`: HPC-pipeline, struktureret omkring `CRF_5edition_hpc.py` og `crf5_sc_pipeline/`.

Derudover indeholder `linux_supercomputer/resultater_hpc/` de tre HPC-resultatmapper, som holdes adskilt, fordi deres `crf_pii_model_v5.pkl`-filer bruges videre i hybridmodellen.

Begge pipeline-mapper bruger nu den faelles fil `data/0000.parquet` i repo-roden. `PARQUET_PATH` peger relativt til repoets rod, saa der kun findes en dataset-kopi i afleveringsmappen.

## Hvilket system de er lavet til

- `windows_baerbar/` er den lokale version, som er sat op til en almindelig baerbar/workstation. Gridsearch bruger som standard `threading`, hvilket ogsaa er kommenteret som mere memory-venligt paa Windows.
- `linux_supercomputer/` er lavet til en Linux-baseret HPC-klynge. Koden laeser scheduler-miljoevariable som `SLURM_CPUS_PER_TASK`, kan saette Linux-memory-limits via `resource`, og skriver runs til en separat output-mappestruktur.

## Koerbarhed i afleveringsmapperne

Mapperne er gjort selvstaendige nok til, at pipelinekoden kan koeres direkte derfra, saa laenge Python-miljoeet har de noedvendige pakker installeret.

Noedvendige Python-pakker:

- `pandas`
- `scikit-learn`
- `sklearn-crfsuite`
- `joblib`
- `pyarrow` eller `fastparquet` til laesning af `0000.parquet`

Valgfri pakke:

- `tqdm` bruges kun til progress bars i gridsearch/HPC-koersler

Eksempler:

- `cd windows_baerbar` efterfulgt af `python CRF_5edition.py`
- `cd linux_supercomputer` efterfulgt af `python CRF_5edition_hpc.py`

Det samme gaelder gridsearch-entrypoints.

## Boer de give samme resultat?

Ikke automatisk, men de er nu naermere hinanden i selve modeltraeningen.

De to pipelines deler den samme kernelogik for:

- dataset-bygning
- traening
- token/entity-metrics
- reporting

Men de er stadig ikke helt konfigureret ens:

- CRF-hyperparametrene i `DEFAULT_CRF_CONFIG` og `DEV_CRF_CONFIG` er nu gjort ens mellem versionerne.
- Lokal pipeline bruger stadig andre standarder omkring datamaengde og validering, blandt andet `DEFAULT_MAX_ROWS = 10000` og `DEFAULT_N_SPLITS = 2`.
- HPC-pipeline bruger `DEFAULT_MAX_ROWS = 30000` og `DEFAULT_N_SPLITS = 9`.
- HPC-pipeline har desuden ekstra valideringslogik for single-split validation og ekstra styring af workers, chunking, memory-limit og output-mapper.

Konklusionen er derfor:

- Hvis begge pipelines koeres med samme dataset, samme seed, samme hyperparametre, samme split-strategi og samme softwareversioner, saa boer selve CRF-modellen i praksis kunne give samme faglige resultat.
- Som koden staar nu, er hyperparametrene til CRF-traeningen ens, men pipelines er stadig ikke identiske, fordi de fortsat adskiller sig i defaults for dataudvaelgelse, validering og runtime-styring.

## Hvad der ikke er taget med

Jeg har samlet:

- de aktive pipeline-filer og entrypoints
- de tre konkrete HPC-resultatmapper med model-artefakter til hybridmodellen

Det, der stadig ikke er taget med, er caches og oevrige hjaelpefiler, som ikke er noedvendige for at forstaa eller koere selve pipeline-koden.

## HPC-resultatmapper i afleveringsstrukturen

For at goere navnene mere ensartede er de tre mapper lagt ind saadan her:

- `linux_supercomputer/resultater_hpc/01_fuldt_datasaet_udvalgte_labels/`
- `linux_supercomputer/resultater_hpc/02_150k_rows_23_labels/`
- `linux_supercomputer/resultater_hpc/03_150k_rows_all_labels_render/`

Indholdet er bevaret, men mappenavnene er gjort mere ensartede og lettere at laese i repoet.
