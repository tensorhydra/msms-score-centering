# Research archive

## Paper

The citation of record is [tensorhydra, version 2, Zenodo](https://doi.org/10.5281/zenodo.25687163). The [deposited PDF](paper/zenodo/tensorhydra-msms-score-centering-v2.pdf) points to this repository's fixed v2.0.0 snapshot. The [original version 2 PDF](paper/spectrum-centering.pdf) points to the study folder in the original research archive. Both copies have the same text and graphics on all 13 pages. The Zenodo deposit updates one hyperlink in the data availability statement.

The [Markdown manuscript](manuscript.md) and [editable Word file](paper/spectrum-centering.docx) preserve the original release. The [Zenodo metadata](paper/zenodo/metadata.json) describes the deposited PDF. The DOI identifies the preprint. The study code and checkpoints are separate research materials.

## Recovering the study

| Material | Location |
| --- | --- |
| Paper, figures, code, plans and outcome frequencies | [Current repository](https://github.com/tensorhydra/msms-score-centering) and [version 2 snapshot](https://github.com/tensorhydra/msms-score-centering/tree/v2.0.0) |
| 36 trained study models and two archived controls | [Version 2 release](https://github.com/tensorhydra/msms-score-centering/releases/tag/v2.0.0) and [model inventory](models/manifest.json) |
| Full GPU comparison, CPU sensitivity and precision estimates | [Matched comparison](results/frozen.csv), [sensitivity results](results/runtime.csv) and [execution record](results/gpu_provenance.json) |
| Original version 2 study package | [GitHub release](https://github.com/kelvinweijun/enveda-casmi-2026/releases/tag/spectrum-centering-v2) |
| Earlier preprint | [Version 1](https://github.com/kelvinweijun/enveda-casmi-2026/releases/tag/spectrum-centering-v1) |
| Competition methods and historical results | [Competition archive](https://github.com/kelvinweijun/enveda-casmi-2026) |
| Original competition model archive | [Hugging Face snapshot](https://huggingface.co/tensorhydra/enveda-casmi-2026-checkpoints/tree/3c9312ff13d19388a8c876dfa493ac322bd35555) |

Clone the repository and follow the [replay instructions](README.md#verify-the-primary-result-without-spectra-or-credentials) for a data-free check. For the trained networks, run `python checkpoints.py all` followed by `python checkpoints.py all --verify-only`. The downloader verifies the release hashes. Repository files have a separate [checksum list](SHA256SUMS).

## External inputs

Rebuilding the original panels from measured spectra requires authorized access to [the Kaggle training file](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/data). The source digest is in [input.sha256](results/input.sha256). Public replication data come from the [pinned MassSpecGym snapshot](https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/tree/018a9542378725cf5620423f930608730c36dd8c). The [MIST](mist_pins.json) and [ICEBERG](ice_pins.json) adapters check the third-party model packages against the recorded digests. The original providers control continuing access to these inputs.
