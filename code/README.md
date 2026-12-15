# Analysis code

Analysis, plotting, prompt preparation, and model inference code for **News brain alignment**.

The accompanying manuscript is *Simple personalized in-context learning aligns large language models with human information preferences and brain representations*.

## Contents

- [Requirements](#requirements)
- [Quick start](#quick-start)
- [Directory structure](#directory-structure)
- [Data paths and outputs](#data-paths-and-outputs)
- [Source Data analysis](#source-data-analysis)
- [Upstream behavioral and neural analyses](#upstream-behavioral-and-neural-analyses)
- [Prompt preparation and model inference](#prompt-preparation-and-model-inference)
- [Statistical conventions](#statistical-conventions)
- [Reproducibility scope](#reproducibility-scope)
- [License](#license)

## Requirements

Use Python 3.10 or later. Run the commands below from the repository root unless stated otherwise.

Install the dependencies for Source Data analysis and numerical plotting:

```bash
python -m pip install -r code/requirements.txt
```

For upstream neural analyses, brain-map plotting, or local model inference, install the extended dependencies:

```bash
python -m pip install -r code/requirements-upstream.txt
```

The extended requirements include the basic requirements. Local inference additionally requires a suitable device and separately obtained model weights; the default device is `cuda`.

## Quick start

```bash
python -B code/source_data_analysis.py --figure all --plot
```

This command uses the six workbooks included in [`data/`](../data/). It exports the adopted worksheets, recomputes the implemented group statistics, and generates numerical panels. It does not call a language model or require API credentials.

## Directory structure

```text
code/
├── source_data_analysis.py       Source Data exports, group statistics, and plots
├── behavioral_analysis.py        MIND and W2R metrics and similarity baselines
├── neural_analysis.py            Decoding, ROI analyses, RSA, and spatial tests
├── plot_brain_maps.py            Slice plots from submitted or archived brain maps
├── prepare_requests.py           Prompt construction and paired-context validation
├── model_inference.py            Local or compatible API inference
├── common.py                     Paths, workbook parsing, and CSV utilities
├── core/
│   ├── __init__.py               Package initialization
│   ├── metrics.py                Tie-aware nDCG@5, AP, and AUC
│   ├── baselines.py              History-profile cosine similarity
│   ├── decoding.py               Standardization and ridge cross-validation
│   ├── anova.py                  Repeated-measures ANOVA and GG correction
│   └── statistics.py             Holm, BH, bootstrap, and sign-flip tests
├── prompts/
│   ├── mind_AO.txt               MIND article-only prompt
│   ├── mind_TH.txt               MIND true-history prompt
│   ├── w2r_AO.txt                W2R article-only prompt
│   └── w2r_TH.txt                W2R true-history prompt
├── config.json                   Paths and study settings
├── requirements.txt              Basic analysis dependencies
├── requirements-upstream.txt     Extended dependencies
├── LICENSE                       MIT software license
└── README.md
```

The `core/` modules are imported by the entry-point scripts and should remain together.

## Data paths and outputs

Paths in [`config.json`](config.json) are resolved relative to `code/`, independently of the current working directory.

| Setting | Default | Purpose |
| --- | --- | --- |
| `paths.data` | `../data` | Input data directory |
| `paths.source_data` | `../data` | Final Source Data workbooks |
| `paths.outputs` | `../outputs` | Generated analysis products |

Analysis entry points accept `--data`, `--source-data`, and `--out` through the shared argument parser. Use the relevant option to override a default path. Inference uses its own `--output` and optional `--hidden-dir` arguments.

Outputs must be outside `code/`. Input workbooks are not rewritten. Repeated analysis runs may overwrite outputs with the same names. The `-B` option suppresses Python bytecode caches.

## Source Data analysis

Analyze all figures:

```bash
python -B code/source_data_analysis.py --figure all --plot
```

Analyze one figure and calculate new paired bootstrap confidence intervals:

```bash
python -B code/source_data_analysis.py --figure 2 --bootstrap 10000 --plot
```

Available figure identifiers are `1`, `2`, `3`, `4`, `5`, `S1`, and `all`.

Results are written under `outputs/figure_<ID>/`:

| Output | Description |
| --- | --- |
| `adopted_tables/*.csv` | Direct exports of the submitted worksheets |
| `recomputed_*.csv` and other analysis-specific CSV files | Newly calculated statistics |
| `numeric_panels.png` and `numeric_panels.pdf` | Numerical plots, generated with `--plot` |

Saved confidence intervals remain in the adopted exports. Newly computed bootstrap intervals and Monte Carlo P values may differ from historical values because the random streams differ.

The documented Figure 1 model-name aliases `qwen2.5_7b` and `qwen25_7b` are normalized in memory for paired analysis. Workbook contents and their direct exports remain unchanged.

## Upstream behavioral and neural analyses

The behavioral and neural recomputations in this section require additional inputs **not included in this repository**: archived trial predictions, participant beta matrices, model representational dissimilarity matrices (RDMs), ROI masks, searchlight geometry, or sign vectors. Brain-map plotting can use the submitted maps already included in `data/`.

Replace `EXTERNAL/archive_data` with an existing archive directory that follows the input layout expected by the scripts.

### Behavioral evaluation

```bash
python -B code/behavioral_analysis.py w2r --data EXTERNAL/archive_data
python -B code/behavioral_analysis.py mind --model qwen25_7b --limit-impressions 10 --data EXTERNAL/archive_data
```

MIND metrics are calculated within each impression, averaged across each user's three target impressions, and then averaged across ten SH draws within each user. W2R correlations and MAE are calculated separately for each shuffle before averaging within participants. Undefined correlations remain `NaN`.

A limited MIND run exports impression-level metrics without reporting incomplete user-level summaries. Use `--predictions` to supply an external CSV or compressed CSV in the trial-level schema expected by the script. The `baseline` subcommand requires `--embedding-input` with precomputed article embeddings.

### Neural analyses

```bash
python -B code/neural_analysis.py rsa --subject first --model qwen25_7b --data EXTERNAL/archive_data
python -B code/neural_analysis.py decoding --subject first --data EXTERNAL/archive_data
python -B code/neural_analysis.py roi --subject first --data EXTERNAL/archive_data
python -B code/neural_analysis.py reference --subject all --model qwen25_7b --data EXTERNAL/archive_data
python -B code/neural_analysis.py searchlight --subject first --centers 10 --data EXTERNAL/archive_data
python -B code/neural_analysis.py fwer --model qwen25_7b --signflips 99 --data EXTERNAL/archive_data
```

`--subject first`, `--centers 10`, `--signflips 99`, and `--limit-impressions 10` select bounded test runs. For full analyses, use `--subject all` where applicable and omit the numerical limits. Neural analyses support `qwen25_7b` and `deepseek_r1_8b`.

After decoding all participants, test group decoding weights:

```bash
python -B code/neural_analysis.py weights --decoder-dir outputs/upstream --data EXTERNAL/archive_data
```

FWER analysis uses archived participant-level spatial differences by default. To analyze newly generated searchlight results for all participants, provide `--searchlight-results EXTERNAL/searchlight_outputs`.

The `rsa`, `reference`, and `searchlight` subcommands accept `--model-rdms EXTERNAL/model_rdms` for new RDMs in the expected model/participant NPZ layout.

### Brain-map plotting

```bash
python -B code/plot_brain_maps.py --figure 3
python -B code/plot_brain_maps.py --figure 5
python -B code/plot_brain_maps.py --figure S1
```

Supported figures are `3`, `5`, and `S1`. The script reads the five submitted NIfTI files in `data/` by default. Figure 3 displays the supplied binary BH-FDR significance mask; it does not reconstruct a t-statistic or decoding-weight map from that mask. Figures 5 and S1 display mean TH-SH RSA effects with FWER significance contours. Nonfinite background voxels are masked for display; the source images are not modified.

An external archive with the original `spatial/figure*/` layout can also be supplied through `--data EXTERNAL/archive_data`.

## Prompt preparation and model inference

### Prepare requests

Provide the following external CSV files:

| Input | Required columns |
| --- | --- |
| Articles | `article_id,title,abstract` |
| Targets | `request_id,user_id,article_id,condition,draw` |
| Contexts | `request_id,position,article_id,response` |

For repeated MIND target articles, an additional `target_id` can distinguish target occurrences.

```bash
python -B code/prepare_requests.py --task w2r --articles EXTERNAL/articles.csv --targets EXTERNAL/targets.csv --contexts EXTERNAL/contexts.csv
```

Each target requires AO, TH, and ten SH requests. AO and TH use draw `0`; SH uses draws `1` through `10`. Each request contains exactly 20 context records at positions `1` through `20`.

- **AO:** Historical article text without response labels. Context metadata retain true responses for validation; labels are omitted from the prompt.
- **TH:** Historical article text paired with observed responses.
- **SH:** The same historical articles and response values, with their pairings permuted. SH uses the TH prompt template.

Context article order must match across conditions. W2R contexts must contain 20 distinct non-target articles. MIND contexts remain fixed across target predictions. The MIND selection helper orders impressions by their timestamps, not their IDs, and requires a `timestamp` or `impression_timestamp` field. ISO 8601 and the original MIND month/day/year timestamp format are accepted.

Before tokenization, trailing whitespace is removed so that the final input ends exactly with `Label:`. Label logits and optional hidden states are therefore taken at the manuscript's specified response position.

### Run a local model

```bash
python -B code/model_inference.py --backend local --model EXTERNAL/checkpoint --requests outputs/w2r_requests.jsonl --output outputs/new_predictions.jsonl --limit 1
```

`--limit 1` executes one request; omit it for a complete run. Model weights must already exist locally. Add `--hidden-dir outputs/hidden` to export layer-specific representations of the final input token before label prediction.

The `openai-compatible` backend requires an explicit Chat Completions endpoint through `--api-url`, a model ID, and credentials in the environment variable selected by `--api-key-env` (default: `MODEL_API_KEY`).

The API backend returns text labels and therefore rejects MIND inference, which requires both 0/1 logits for ranking.

Inference writes JSONL. Behavioral analysis expects its documented CSV schema, and neural analysis expects NPZ RDMs. Automatic conversion utilities are not included in this compact release.

## Statistical conventions

| Analysis | Test or correction |
| --- | --- |
| MIND prediction | Holm correction across 12 comparisons |
| W2R prediction | Holm correction across 32 comparisons |
| Layer-averaged model-behavior RSA | Holm correction across two comparisons |
| Focal-ROI model-brain RSA | 99,999 participant sign flips; absolute mean paired difference; Holm correction across six comparisons |
| Layer-wise RSA | GG correction followed by Holm correction across six ANOVA effects per model |
| Final-layer comparisons | TH-AO and TH-SH only; Holm correction across two comparisons per model and outcome |
| ROI activity-rating associations | Fisher z group tests; BH-FDR across nine ROIs |
| Decoding weights | BH-FDR across 61,825 voxelwise tests |
| Searchlight TH-SH comparisons | 9,999 shared participant sign flips; maximum absolute t across 34,524 centers; FWER controlled separately per model |

Confidence intervals are pointwise 95% percentile bootstrap intervals using 10,000 user- or participant-level resamples, preserving condition pairing. They are not simultaneous intervals adjusted for multiple comparisons.

## Reproducibility scope

The included workbooks support the Source Data workflow above. The repository does not include raw imaging, first-level GLM inputs, model weights, complete historical API settings, or all final context-selection logs.

Executing an analysis on archived inputs does not establish a request-by-request replay of the final prompt protocol. Numerical panels and brain slices do not reproduce manually composed manuscript illustrations.

See the [project overview](../README.md) and [data guide](../data/README.md) for the included materials.

## License

The code is distributed under the [MIT License](LICENSE). This software license does not automatically apply to external datasets, participant-derived data, news text, or pretrained models.
