# Phylo-Scale

Phylo-Scale uses task-adaptive multi-scale phylogenetic group learning for
microbiome status classification. It supports binary and five-class classification 
and leave-one-cohort-out (LODO) evaluation.

**Layout:** [`src/`](src/) for code, [`data/`](data/) for experiment inputs,
and [`SOURCE_MAP.md`](SOURCE_MAP.md) for dataset sources.

## Installation

Use Python 3.9. Run commands from the repository root.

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

For five-class classification, use `ASD,CRC,HC,IBD,IBS` or codes
`0,1,2,3,4` in that order. For input counts in binary classification,
use `--abundance-transform total` to apply total-sum normalization.

For custom classification or separate LODO preparation and training, see
the command-line help:

```sh
python -m src.phylo_scale.binary --help
python -m src.phylo_scale_multiclass --help
python -m src.phylo_scale_lodo --help
```

## Paper training commands

Run each command from the downloaded repository root after installing the
dependencies. Each command reads the bundled inputs and fixed splits, prepares
the model inputs locally, and trains all folds. Use a new `--run-dir` for each
run. The entry point uses CUDA when available and CPU otherwise.

Add `--smoke` to train fold 1 for one epoch. Rebuilt preprocessing assets
(including DeepWalk initialization) may differ across software versions.
For LODO, `lodo_summary.json` reports ROC-AUC calculated from pooled
held-out predictions.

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

### Gastritis 16S simulation (low perturbation)

```sh
python -m src.paper gastritis_16s_simulation_low --run-dir runs/gastritis_simulation_low
```

### Gastritis 16S simulation (high perturbation)

```sh
python -m src.paper gastritis_16s_simulation_high --run-dir runs/gastritis_simulation_high
```

Both simulation commands reuse the original paired five-fold splits and
tree-only graph, HAC, and DeepWalk initialization files for Figure 2.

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
