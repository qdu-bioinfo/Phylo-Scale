# Dataset and Experiment Sources

The [repository guide](README.md) contains the run commands. The
[`.gitignore`](.gitignore) explicitly permits 96 input files and excludes
generated assets and training outputs.

## Dataset sources

| Directory under `data/` | Samples / features | Source and use |
| --- | ---: | --- |
| `ibd_16s/` | 2,010 / 416 | [Phylo-Spec IBD](https://github.com/qdu-bioinfo/Phylo-Spec#supplementary), binary CV |
| [`crc_16s/`](#crc-16s) | 412 / 1,495 | PhyloGCNE, binary CV and six-cohort LODO |
| `gastritis_16s/` | 783 / 1,733 | PhyloGCNE, gastritis versus gastric cancer |
| `dietary_fiber_16s/` | 2,270 / 930 | PhyloGCNE, dietary fiber intervention |
| `t2d_wgs/` | 109 / 420 | PhyloGCNE, binary CV |
| `crc_wgs/` | 141 / 354 | PhyloGCNE, scale and weighting analyses |
| [`ibd_14cohort/`](#ibd-14-cohort-lodo) | 8,316 / 1,853 | [Kubinski et al.](https://doi.org/10.3389/fgene.2022.784397), 14-cohort LODO |
| [`five_class_16s/`](#five-class-16s) | 1,982 / 585 | PhyloGCNE, five-class CV |

The [PhyloGCNE data](https://github.com/xu-research-lab/PhyloGCNE/tree/main/data)
use archived commit `acbcb7525692d7ebf74b515d18f7e4d8dca7096f`.
The five CSV-based binary datasets provide `abundance.csv`, `labels.csv`,
`phylogeny.nwk`, and `folds/fold_1.csv` through `fold_5.csv`.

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
Preparation applies TSS and reuses the archived graph assets.

### Five-class 16S

The PhyloGCNE `Multi_classification/` input includes `table.biom`,
`metadata.tsv`, `phylogeny.nwk`, and five train/test BIOM pairs in `data/`.
The paper command converts the table and labels to CSV in the run directory.
It uses the original test IDs and the stratified 10% internal validation splits
(seed 42), bundled as `data/five_class_16s/paper_cv5_splits.csv`.

### Fixed paper splits

The six binary cross-validation tasks and the five-class task use
`paper_cv5_splits.csv` in each dataset directory. The two LODO tasks
use `paper_lodo_splits.csv`. These are copies of the original sample
assignments. The paper commands do not need the archived workspace.

### Archived LODO inputs

For access to the original initialization outside the release, use
`experiments/ibd_14cohort_lodo/prepared_data/` or
`experiments/crc_phylogcne_lodo/prepared_data/` from the comparison
workspace. These contain the relative-abundance matrix, sample IDs, graph
assets, and the respective LODO split CSV. CRC DeepWalk values may differ
when rebuilt, so use the archived CRC inputs for the original initialization.

## Archived experiments

Paths are relative to `TAMPG_comparison_workspace/`. These workflows
are not needed for ordinary training from the release.

| Paper experiment | Archive |
| --- | --- |
| Paired Gastritis 16S simulation | `experiments/gastritis16s_local_composition_simulation/` |
| CRC WGS scale and weight analyses | `experiments/crc_wgs_resolution_ablation/` and `experiments/wgs_binary_cv5/` |
| Public classification benchmarks | `experiments/ibd_phylospec_cv5/`, `experiments/unified_ibd_crc_cv5/`, `experiments/additional_16s_cv5/`, `experiments/wgs_loss_cv5/` (T2D), `experiments/multiclass_16s_cv5/` |
| Cross-cohort comparisons | `experiments/ibd_14cohort_lodo/`, `experiments/crc_phylogcne_lodo/`, and `comparisons/ibd_crc_lodo_figure7_20261121_v1/` |
