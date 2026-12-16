# Command-line usage

Use the command-line runner to execute the datasets defined in a YAML
configuration. The example configuration is a template: replace its input
paths and adjust its optional workflows to match the files available to you.

## Run a configuration

Run these commands from the SimuTME repository root in an environment where
SimuTME and its dependencies are installed:

```bash
cp src/config_example.yaml config.yaml
```

Edit `config.yaml`, then start the simulation:

```bash
python src/main_simu_bulk.py --config config.yaml
```

The runner executes every entry under `datasets` in YAML order. To run only
some datasets, keep only those entries in your working configuration. Paths in
the YAML are resolved from the current working directory, so relative paths
such as `./datasets/...` are relative to the repository root when you run the
command above. Use absolute paths when your data lives elsewhere.

To see the available command-line options, run:

```bash
python src/main_simu_bulk.py --help
```

The runner checks that the configuration file exists and that it contains a
nonempty `datasets` mapping. It reports invalid configuration structure before
starting the simulation.

## Configure email notifications

You can request one completion email after every configured dataset finishes
successfully. Email settings are optional, and an email delivery failure does
not change a successful simulation result.

Copy the [email config example](../src/simutme/email.local.example.yaml) to
`email.local.yaml`, replace its placeholder values, and pass the file:

```bash
cp src/simutme/email.local.example.yaml email.local.yaml
simutme --config config.yaml --email-config email.local.yaml
```

An explicit `--email-config` file takes precedence over environment settings.
If you omit the option, set `SIMUTME_EMAIL_SENDER`,
`SIMUTME_EMAIL_RECEIVER`, `SIMUTME_EMAIL_PASSWORD`, and
`SIMUTME_SMTP_SERVER`. `SIMUTME_SMTP_PORT` is optional and defaults to `465`.
If no complete settings are available, SimuTME skips the email notification.
The local `email.local.yaml` filename is ignored by Git.

## Set input paths

The `src/config_example.yaml` file lists the supported paths under `paths`.
SimuTME does not download or include the biological input datasets; point each
entry to files prepared for your analysis. In particular, build the merged
single-cell file from the datasets named in `constants.sc_dataset_ids`, and
use TCGA expression and annotations from the same reference-data preparation
workflow so their sample IDs and labels stay aligned.

| Configuration field | What it points to | Where to get or prepare it |
| --- | --- | --- |
| `simu_bulk_dir` | Writable directory for generated datasets and diagnostics. | Choose a project output directory. SimuTME creates output subdirectories under it. |
| `merged_sc_dataset_file_path` | Merged single-cell RNA-seq AnnData file (`.h5ad`) used to generate SCT profiles. | Download the merged reference (2.13 GiB) from [Figshare](https://figshare.com/ndownloader/files/44325881)|
| `tcga_merged_tpm_file_path` | TCGA reference expression matrix used by Mixed filtering and PCA comparison in the example configuration. | Download the TPM matrix (7,699 samples from 19 cancer types; 354 MB) from [Figshare](https://figshare.com/ndownloader/files/44597560).|
| `tcga2cancer_type_file_path` | TCGA sample-to-cancer-type annotation. | Use the [TCGA sample-to-cancer-type CSV](https://github.com/OnlyBelter/DeSide_mini_example/blob/main/datasets/TCGA/tpm/tcga_sample_id2cancer_type.csv) corresponding to the expression matrix.|
| `high_corr_gene_file_path` | Optional shared high-correlation gene-list file. | Use a previously generated or prepared gene list with a `gene_name` column or one column of gene names. Set it to `null` when you do not have a reusable list; filtering workflows that need a list must then configure a correlation source as described in the [configuration reference](configuration_io.md). |
| `gep_filtering_reference_file` | Optional expression reference for Mixed GEP filtering. | Use a TCGA-like reference matrix. If unset or `null`, SimuTME uses `tcga_merged_tpm_file_path`; a dataset-level value overrides this shared path. |
| `gene_filtering_reference_file` | Optional reference for fixed-gene selection when GEP filtering is disabled. | Use a TCGA-like reference matrix. If unset or `null`, SimuTME uses `tcga_merged_tpm_file_path`; a dataset-level value overrides this shared path. |
| `pred_cell_prop_file_path` | Optional predicted cell-proportion matrix shared by Mixed datasets. | The example uses `./datasets/predicted_cell_proportion_by_DeSide/Table_S3.csv`. Dirichlet sampling uses it to estimate alpha values; segment sampling uses it for per-cell-type caps only with GEP filtering enabled. If a dataset uses neither mode, the shared path is unused. A dataset-level value overrides it. |
| `sorted_bulk_expr_file_path` | Sorted-bulk reference expression matrix for optional SCT imputation. | Download the linear-TPM expression matrix (gene by sample, 2.46 GiB) from [BostonGene Kassandra](https://science.bostongene.com/kassandra/api/download/all_models_expr.tsv).|
| `sorted_bulk_annot_file_path` | Sample annotations for the sorted-bulk expression matrix. | Download the [BostonGene Kassandra all-models annotation file](https://science.bostongene.com/kassandra/api/download/all_models_annot.tsv). Its sample IDs must match the expression-matrix header, and it must include the cell-type column named by `parameters.sorted_bulk_cell_type_col` (default: `Tumor_model_annot`). |
| `sorted_bulk_cell_type_mapping_file_path` | Mapping between generated SCT labels and sorted-bulk cell-type labels. | Prepare a CSV with `cell_type_SCT_N6K_13Jul`, `cell_type_Kassandra_SortedBulk`, and `included` columns. Set `included` to `1` or `0` for each mapping row. |

Keep the five core path keys shown in the example because `SimuConfig` expects
them. Set an unused reference, such as `high_corr_gene_file_path` or a TCGA
path that no enabled workflow needs, to `null` instead of deleting its key.
Provide real files whenever an enabled filtering or comparison workflow uses
those references.

Keep each expression matrix aligned with its own sample annotations. TCGA and
sorted-bulk references serve different workflows, so do not substitute one
reference for the other. Keep source and preprocessing details with your
analysis so the simulation can be reproduced.

## Match paths to enabled workflows

The example YAML enables several optional operations, so it needs more input
files than a basic SCT simulation:

- Mixed GEP filtering and PCA comparison use the TCGA expression reference.
- Cancer-type-specific reference selection with `filtering_ref_types` also
  needs the TCGA annotation file.
- `apply_sorted_bulk_imputation: true` on the example SCT dataset requires all
  three sorted-bulk paths. If you do not have a matched sorted-bulk reference,
  set `apply_sorted_bulk_imputation: false` and change any Mixed reference from
  `version: "sorted_bulk_imputed"` to `version: "original"`.
- A Mixed dataset with `sct_reference.source_type: "path"` needs an existing
  SCT `.h5ad` at `sct_reference.file_path`. Alternatively, use
  `source_type: "generated_dataset"` to refer to an SCT dataset earlier in the
  same configuration.
- When Mixed gene filtering uses `high_corr_gene`, provide a reusable gene
  list or configure an earlier unfiltered Mixed dataset as its correlation
  source. See the [Mixed workflow guide](workflow_mixed.md) and
  [configuration reference](configuration_io.md) for the selection rules.

If you do not have an optional reference, disable the workflow that consumes
it or change the relevant dataset settings. Do not leave example values such
as `path/to/merged_tpm.csv` in a configuration you run.

## Example path configuration

Replace these example locations with files available on your system. The
absolute paths below are illustrative:

```yaml
paths:
  simu_bulk_dir: "./results/simutme"
  tcga2cancer_type_file_path: "/data/reference/tcga_sample_to_cancer_type.csv"
  tcga_merged_tpm_file_path: "/data/reference/tcga_tpm_samples_by_genes.csv"
  high_corr_gene_file_path: null
  merged_sc_dataset_file_path: "/data/single_cell/merged_sc_dataset.h5ad"
  sorted_bulk_expr_file_path: "/data/sorted_bulk/expression.csv"
  sorted_bulk_annot_file_path: "/data/sorted_bulk/annotation.tsv"
  sorted_bulk_cell_type_mapping_file_path: "/data/sorted_bulk/cell_type_mapping.csv"
```

For detailed input formats, configuration precedence, and output descriptions,
see the [configuration and I/O reference](configuration_io.md), the
[SCT workflow guide](workflow_sct.md), and the [Mixed workflow guide](workflow_mixed.md).
