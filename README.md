# News brain alignment

Data and analysis code accompanying:

**Simple personalized in-context learning aligns large language models with human information preferences and brain representations**

The study examines news-click prediction, willingness-to-read prediction, and correspondence between language-model representations, individual preferences, and brain activity.

## Repository structure

```text
news-brain-alignment/
├── code/          Analysis, plotting, prompting, and inference scripts
├── data/          Six final Source Data workbooks and five brain maps
├── LICENSE        MIT license for software
├── .gitignore     Excludes generated outputs, caches, and local credentials
└── README.md
```

The source workbooks contain adopted individual-level results, summaries, and statistical tables. Newly calculated results are written separately to `outputs/`; input data are not modified.

## Quick start

Use Python 3.10 or later. From the repository root:

```bash
python -m pip install -r code/requirements.txt
python -B code/source_data_analysis.py --figure all --plot
```

This command reads the six included workbooks, exports their worksheets, recomputes the implemented group statistics, and draws numerical panels. It does not call a language model or require API credentials.

```text
outputs/
├── figure_1/
├── figure_2/
├── figure_3/
├── figure_4/
├── figure_5/
└── figure_S1/
```

Each figure directory contains `adopted_tables/` with workbook exports and separate recomputed statistics. With `--plot`, it also contains numerical-panel PNG and PDF files.

Optional newly calculated behavioral confidence intervals:

```bash
python -B code/source_data_analysis.py --figure 2 --bootstrap 10000
```

Saved adopted confidence intervals remain in the exported source tables. Newly executed random resampling need not reproduce historical endpoints or Monte Carlo P values exactly.

## Included data and analysis scope

See `data/README.md` for all 11 data files and `code/README.md` for the script guide.

The included data support Source Data inspection, implemented group-level statistical recalculation, and numerical-panel plotting. The five included NIfTI files also provide spatial effects and significance masks.

With the extended dependencies installed, `code/plot_brain_maps.py --figure 3`, `--figure 5`, and `--figure S1` plot the included maps. Figure 3 shows a binary significance mask; Figures 5 and S1 show mean RSA differences with significance contours.

Upstream behavioral and neural scripts are supplied, but their archived trial predictions, participant beta matrices, model RDMs, ROI masks, searchlight geometry, and sign vectors are **not included in this repository**. Running those scripts requires separately supplied inputs via `--data`. Model weights, full hidden states, original imaging data, and API credentials are also not included.

The model inference interface supports a new execution with reader-provided inputs. It is not a reconstruction of all historical API calls or final selected-context logs. New prediction JSONL and hidden states require conversion to the analysis scripts' documented input formats.

The numerical plots are data views; they do not reproduce manually arranged manuscript illustrations.

## License

The MIT license applies to the software. It does not automatically license the source datasets, participant-derived data, news text, or pretrained model weights. Any applicable original access and usage conditions continue to apply.
