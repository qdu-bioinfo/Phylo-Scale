# Dataset Sources

The [repository guide](README.md) contains the run commands. The
[`.gitignore`](.gitignore) explicitly permits 110 input and simulation metadata
files and excludes other generated assets and training outputs.

## Dataset sources

| Directory under `data/` | Samples / features | Source and use |
| --- | ---: | --- |
| `ibd_16s/` | 2,010 / 416 | [Phylo-Spec IBD](https://github.com/qdu-bioinfo/Phylo-Spec#supplementary), binary CV |
| [`crc_16s/`](#crc-16s) | 412 / 1,495 | PhyloGCNE, binary CV and six-cohort LODO |
| `gastritis_16s/` | 783 / 1,733 | PhyloGCNE, gastritis versus gastric cancer |
| [`gastritis_16s_simulation/`](#paired-gastritis-16s-simulation) | 783 / 1,733 per condition | Paired low/high background perturbation simulation (Figure 2) |
| `dietary_fiber_16s/` | 2,270 / 930 | PhyloGCNE, dietary fiber intervention |
| `t2d_wgs/` | 109 / 420 | PhyloGCNE, binary CV |
| `crc_wgs/` | 141 / 354 | PhyloGCNE, scale and weighting analyses |
| [`ibd_14cohort/`](#ibd-14-cohort-lodo) | 8,316 / 1,853 | [Kubinski et al.](https://doi.org/10.3389/fgene.2022.784397), 14-cohort LODO |
| [`five_class_16s/`](#five-class-16s) | 1,982 / 585 | PhyloGCNE, five-class CV |

The [PhyloGCNE data](https://github.com/xu-research-lab/PhyloGCNE/tree/main/data)
use archived commit `acbcb7525692d7ebf74b515d18f7e4d8dca7096f`.
The five CSV-based binary datasets provide `abundance.csv`, `labels.csv`,
`phylogeny.nwk`, and `folds/fold_1.csv` through `fold_5.csv`.

### Paired Gastritis 16S simulation

The `gastritis_16s_simulation/low/` and `high/` directories contain the original
simulated abundance tables, artificial binary labels, and reference tree used
in Figure 2. Each abundance CSV uses `Sample_ID`, 1,733 species columns, and a
trailing `Group` column containing the artificial class label. Exclude `Group`
from model inputs. The labels CSV uses `Sample_ID,Group,label`.

Both conditions use the same sample IDs, labels, tree, and
`cv5_split_long.csv` (`sample_id,fold,split,label`). The target-branch members
are listed in `target_clades.csv`; the simulation parameters and generation
checks are in `generation_report.json`. Only the background perturbation
intensity differs between the paired datasets.

The shared `graph/` directory contains the original species order, tree graph,
HAC partitions and initial DeepWalk embeddings. The simulation commands
reconstruct the aligned abundance matrices from the CSV files and reuse these
tree-only assets, the fixed splits and the original training configuration.
No supervised checkpoints or prepared sample matrices are bundled.

### CRC 16S

The [official CRC 16S directory](https://github.com/xu-research-lab/PhyloGCNE/tree/main/data/CRC_16S)
provides `table.biom`, `metadata.tsv` (`sample_id,group`), and `phylogeny.nwk`.
The release includes all five regular CV pairs in `data/` and all six
LODO pairs in `data_loso/`. The paper commands use the corresponding
fixed split table, so neither evaluation resamples the partitions.

### IBD 14-cohort LODO

Use `data/ibd_14cohort/aligned_counts/` with `X_all_aligned.npy` (counts),
`sample_ids.csv`, `ibd_metadata.csv` (`SampleID,project,label,count_sum`),
`otu_names.txt`, `tree_graph_nodes.csv`, `otu_graph_edges.npz`,
`deepwalk_initial_graph_node_embedding.npy`, and `hac_multiscale_clusters.npz`.
The matching tree is `data/ibd_14cohort/14-1853-mydata-fsttree.nwk`.
Preparation applies TSS and reuses the bundled graph assets.

### Five-class 16S

The PhyloGCNE `Multi_classification/` input includes `table.biom`,
`metadata.tsv`, `phylogeny.nwk`, and five train/test BIOM pairs in `data/`.
The paper command converts the table and labels to CSV in the run directory.
It uses the original test IDs and the stratified 10% internal validation splits
(seed 42), bundled as `data/five_class_16s/paper_cv5_splits.csv`.

### Fixed paper splits

The six public binary cross-validation tasks and the five-class task use
`paper_cv5_splits.csv` in each dataset directory. The two LODO tasks
use `paper_lodo_splits.csv`; the paired simulation uses `cv5_split_long.csv`.
These files preserve the original sample assignments. All paper commands
use the inputs included in this repository.
