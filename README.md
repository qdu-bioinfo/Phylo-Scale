# Phylo-Scale

Phylo-Scale uses task-adaptive multi-scale phylogenetic group learning for
microbiome status prediction. It supports binary and five-class classification
and leave-one-cohort-out (LODO) evaluation.

**Layout:** [`src/`](src/) for code, [`data/`](data/) for experiment inputs,
and [`SOURCE_MAP.md`](SOURCE_MAP.md) for dataset sources and archived workflows.

## Installation

Use Python 3.9. Run the release commands from the repository root. The
binary and five-class commands use CUDA when available and CPU otherwise.

```sh
python -m pip install -r requirements.txt
```

## Input format

| File | Format |
| --- | --- |
| Abundance CSV | `sample_id` plus one column per feature |
| Labels CSV | `sample_id,label`; binary labels are 0 and 1 |
| Newick tree | Leaves match abundance columns; non-root edges have branch lengths |
| Optional splits CSV | `sample_id,split` with `train`, `val`, or `test`; add `fold` for fixed five-class CV |

## Binary classification

This example uses the archived IBD 16S fold 1. Omit `--splits` for a new
stratified split. Use `--abundance-transform total` for count inputs that
need total-sum normalization.

```sh
python -m src.phylo_scale.binary fit --abundance data/ibd_16s/abundance.csv --labels data/ibd_16s/labels.csv --tree data/ibd_16s/phylogeny.nwk --splits data/ibd_16s/folds/fold_1.csv --run-dir runs/ibd_16s_fold1
python -m src.phylo_scale.binary predict --abundance new_samples.csv --run-dir runs/ibd_16s_fold1 --output runs/ibd_16s_fold1/predictions.csv
```

## Five-class classification

Convert the [five-class inputs](SOURCE_MAP.md#five-class-16s) to the CSV
format above. Use `ASD,CRC,HC,IBD,IBS` or codes `0,1,2,3,4` in that order.
For official five-fold evaluation, provide the archived splits with
`--splits`; `--cv5` by itself generates new splits.

```sh
python -m src.phylo_scale_multiclass fit --abundance abundance.csv --labels labels.csv --tree tree.nwk --run-dir runs/five_class
python -m src.phylo_scale_multiclass predict --abundance new_samples.csv --run-dir runs/five_class --output runs/five_class/predictions.csv
```

## Leave-one-cohort-out (LODO)

Use the [IBD 14-cohort inputs](SOURCE_MAP.md#ibd-14-cohort-lodo) or
[CRC 16S LODO inputs](SOURCE_MAP.md#crc-16s). Pass an original
[`prepared_data/` directory](SOURCE_MAP.md#archived-lodo-inputs) to
`--prepared-dir` to skip preparation.

```sh
python -m src.phylo_scale_lodo ibd prepare --aligned-counts-dir data/ibd_14cohort/aligned_counts --tree data/ibd_14cohort/14-1853-mydata-fsttree.nwk --output-dir prepared/ibd
python -m src.phylo_scale_lodo ibd train --prepared-dir prepared/ibd --run-dir runs/ibd

python -m src.phylo_scale_lodo crc prepare --biom data/crc_16s/upstream/table.biom --metadata data/crc_16s/upstream/metadata.tsv --tree data/crc_16s/upstream/phylogeny.nwk --official-splits data/crc_16s/upstream/data_loso --output-dir prepared/crc
python -m src.phylo_scale_lodo crc train --prepared-dir prepared/crc --run-dir runs/crc
```

LODO training defaults to CUDA; explicitly select CPU on CPU-only systems.
Use `--epochs 1 --folds 1` for a one-fold check. The full LODO result in
`lodo_summary.json` pools all held-out predictions before calculating ROC-AUC.

## Paper training commands

Run each command from the downloaded repository root after installing the
dependencies. Each command reads the bundled inputs and fixed splits, prepares
the model inputs locally, and trains all folds. Use a new `--run-dir` for each
run. The entry point uses CUDA when available and CPU otherwise.

Add `--smoke` to train fold 1 for one epoch. Rebuilt preprocessing assets
(including DeepWalk initialization) may differ across software versions.

### IBD 16S (five-fold CV)

```sh
python -m src.paper ibd_16s --run-dir runs/ibd_16s
```

### CRC 16S (five-fold CV)

```sh
python -m src.paper crc_16s --run-dir runs/crc_16s
```

### Gastritis 16S

```sh
python -m src.paper gastritis_16s --run-dir runs/gastritis_16s
```

### Dietary Fiber 16S

```sh
python -m src.paper dietary_fiber_16s --run-dir runs/dietary_fiber_16s
```

### CRC WGS

This trains the full model, not the scale ablations.

```sh
python -m src.paper crc_wgs --run-dir runs/crc_wgs
```

### Five-class 16S

```sh
python -m src.paper five_class_16s --run-dir runs/five_class_16s
```

### IBD 16S (14-cohort LODO)

```sh
python -m src.paper ibd_14cohort_lodo --run-dir runs/ibd_14cohort_lodo
```

### CRC 16S (six-cohort LODO)

```sh
python -m src.paper crc_16s_lodo --run-dir runs/crc_16s_lodo
```
