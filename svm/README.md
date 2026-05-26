# SVM-guide

- `standalone/`: lokal TF-IDF + SVM-model, gridsearch og traeningsscript.
- `hpc_pipeline/`: HPC-versionen af SVM-pipelinen.
- `results/`: den konkrete hybrid-SVM-runmappe, som rapportvaerktoejet bruger.

Alle SVM-scripts laeser nu datasættet fra `../data/0000.parquet` relativt til repo-roden.
