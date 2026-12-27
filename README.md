# Shared score offsets obscure isomer discrimination in neural MS/MS retrieval

**tensorhydra** · [Zenodo preprint](https://doi.org/10.5281/zenodo.25687163) · [PDF](paper/zenodo/tensorhydra-msms-score-centering-v2.pdf) · [Word](paper/spectrum-centering.docx) · [Markdown](manuscript.md) · [Model guide](models/README.md) · [Checkpoints](https://github.com/tensorhydra/msms-score-centering/releases/tag/v2.0.0)

## Cite the preprint

tensorhydra (2026). *Shared score offsets obscure isomer discrimination in neural MS/MS retrieval* (Version 2) [Preprint]. Zenodo. [https://doi.org/10.5281/zenodo.25687163](https://doi.org/10.5281/zenodo.25687163)

The [Zenodo record](https://zenodo.org/records/25687163) distributes the paper under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This license applies to the preprint PDF only. The [archive guide](ARCHIVE.md) lists the paper, software, model files and external inputs.

## Study overview

Can a model distinguish two isomers even when it ranks the same structure first for both spectra? We test each candidate against its own measured spectrum and compare the winner with the direction of the score change. The table shows how subtracting a background score affected a fingerprint network on formulas held out of training.

| Panel | Held-out formula pairs | Raw top 1 | Matched centering | Pooled centering |
| --- | ---: | ---: | ---: | ---: |
| enveda-180, timsTOF | 4,096 | 53.46% | 62.98% | 62.86% |
| pluskal_ms2, Orbitrap | 2,474 | 51.01% | 56.60% | 56.36% |

The study supports comparing against a pooled background. The two main panels do not establish that mass matching is necessary. Query-based centering assumes access to other unlabeled spectra. Both members of each formula are scored once per seed. Candidate coverage is guaranteed. These are research measurements on restricted populations.

### Comparison on the same pairs

Both pretrained systems produced valid scores for all 6,570 pairs. The table excludes pairs with either connectivity in the public MassSpecGym training or validation folds. Actual pretraining exposure is uncertain. Accuracies are for a binary choice with guaranteed target presence.

| Panel | Screened pairs | MIST raw → centered | ICEBERG raw → centered |
| --- | ---: | ---: | ---: |
| A · timsTOF | 4,095 | 63.71% → 67.19% | 95.76% → 95.69% |
| B · Orbitrap | 1,707 | 67.14% → 69.42% | 95.62% → 95.66% |

MIST gained 3.48 and 2.28 percentage points. The intervals for ICEBERG include zero in both panels. See [all estimates and paired contrasts](results/frozen.csv) and the [original versus additional pairs](results/runtime.csv). On 2,004 selected MassSpecGym test queries with longer candidate lists, the original fingerprint network's mean reciprocal rank rose from 0.0847 to 0.0955 and its top-1 change remained uncertain.

## Choose a starting point

- **Check the published estimates** with the NumPy replay below. No downloads beyond this repository and NumPy are needed.
- **Use trained models** with `python checkpoints.py study` for the 36 study networks or `python checkpoints.py all` to include the two archived controls. The [model guide](models/README.md) explains which split and checkpoint to use.
- **Repeat the public replication** with MassSpecGym on panels C and D. The main A and B experiments require separate permission to access the original spectra.
- **Review the design** in the [primary plan](protocol.md), [external plan](external-plan.md), [amendments](amendments.md), [frozen-model plan](baseline-plan.md), [learning curves](extension.md) and [GPU methods](version-2.md).

![How the centering gain changes with training duration on four panels](figures/curves.png)

*Change in accuracy after centering, in percentage points. Each point shows a checkpoint with a conditional 95% interval. The learning curves were added after the first public replication.*

## Verify the primary result without spectra or credentials

Use Python 3.11 in this directory. The commands below require only NumPy and the standard library. The tests exercise margin signs, ties, exchange of candidates, donor selection by index, exposure masks, rank averaging, complete model coverage and peak binning.

```sh
python -m pip install numpy==1.26.4
python -m unittest -v test_study test_checkpoints
python replay.py
python compare.py
python gpu_sensitivity.py
```

The replay verifies 36 means in three exposure arms from aggregate frequencies. The reference changes in percentage points are 9.521 [8.744, 10.282] and 5.585 [4.574, 6.615]. Sorting observations by outcome changes the random bootstrap samples slightly. The sorted replay gives [8.752, 10.295] and [4.554, 6.615]. The frozen comparisons use the sorted order throughout. Run without Python optimization so the consistency assertions are active. Use a working copy because compare.py regenerates results/frozen.csv.

## Refit from public data without competition access

Panels C and D use only the public MassSpecGym 1.5 training partition. Each network is trained from scratch. Neither pretrained system is evaluated on C or D. The initial 24-epoch attempt gave uncertain changes of +0.55 and −0.83 percentage points. A post hoc learning-curve analysis at 768 updates gave +5.27 and +4.20 points. The smaller panels have fewer updates per epoch. Overlap in chemistry between collections is possible.

```sh
python -m pip install -r requirements.txt
python open_study.py
python open_study.py --fit
python steps.py C D
```

See [curves for C](results/curve_C.csv) and [D](results/curve_D.csv). Each includes a calibration mean from 1,024 additional formulas. The 72, 168, 480 and 768 checkpoints correspond to the original 24 epochs on D, C, B and A respectively.

## Reproduce from the original inputs

Use a fresh working copy because the commands regenerate the tables. The reference run used Python 3.11, Windows, CPU and three PyTorch threads. See [requirements.txt](requirements.txt). Binary builds, floating-point operations and RDKit versions can affect ties and fitted weights.

1. Obtain [train.parquet from the competition](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/data) under its applicable access terms. Verify the source against [input.sha256](results/input.sha256). The standalone exclusion list contains the SHA-256 digests of 928 earlier validation identities (first InChIKey block). The plan and source hashes refer to the exact byte sequences used in this run.
2. Install dependencies and run the commands below. No external service or GPU is required for model fitting. Intermediate inputs, per-pair margins and new SafeTensors files go to `cache/`. Never publish that entire directory because it contains source spectra and structures.

```sh
python -m pip install -r requirements.txt
python prepare.py /path/to/train.parquet
python study.py
python controls.py
python diagnostics.py
python pairwise.py
```

To skip training, run `python checkpoints.py study` after preparation. Use `python study.py --from-checkpoints` and `python pairwise.py --from-checkpoints` in place of their fitting commands. Keep the other steps in the same order. The fitting commands overwrite their corresponding weights, so keep refits and downloaded models in separate working copies.

3. The archived FPNet and GraphNet comparisons in Figure 2 use the [inference modules](control_models/) in this repository. The first two commands below are optional for the main experiment.

```sh
python checkpoints.py controls
python controls.py --frozen
python summarize.py
python audit.py --export
python replay.py --export
python steps.py A B
```

4. For the external study, use `fetch.py` to stream roughly 632 MB from [MassSpecGym 1.5](https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/tree/018a9542378725cf5620423f930608730c36dd8c). The script hashes each complete file and retains only the protonated test records and their candidate lists. Run the second evaluation after the new pairwise models have been fit. The same query selection must give sample digest `8859088deb4eabb07f50eaa63a958b58395502451aa9378ded5f2c3605ef2f83`.

```sh
python fetch.py
python external.py
python external.py --pairwise
```

5. Run the [frozen model comparison](results/frozen.csv) after generating A and B. Check [coverage](results/coverage.json) before comparing methods. The screen uses both v1 and v1.5 train and validation partitions, a proxy for exposure. The code verifies downloaded artifacts against pinned SHA-256 hashes before inference. Review upstream source code and terms before use. CPU inference can take several hours. Start with an empty cache for a new run. ICEBERG resumes completed pairs on interruption.

```sh
python overlap.py
python mist_cpu.py --fetch
python mist_cpu.py
python make_job.py YOUR_KAGGLE_USERNAME
```

Follow the [GPU instructions](version-2.md) to generate the two ICEBERG margin files under cache/gpu-v2. Then run the commands below. The CPU subset is needed only to rebuild the original-sample agreement counts.

```sh
python compare.py --collect kaggle
python ice_cpu.py --fetch
python ice_cpu.py --limit 1024
python gpu_sensitivity.py --export
```

MIST uses the [Zenodo weights](https://zenodo.org/records/11580401) and [MassSpecGym implementation](https://github.com/Janne98/mist/tree/16b44380097c658f36a4e6043a63988f47abf9ce). ICEBERG uses the [packaged predictor](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-iceberg) derived from [ms-pred](https://github.com/coleygroup/ms-pred/tree/708148c2a8eb0c32120644436fefd2fe90cd2214). The local adapters replace training-only base classes and logging hooks, load weights strictly and run in evaluation mode. Local ICEBERG uses RDKit 2026.03.6. The original package targets 2025.03.6 and changes in kekulization can affect predictions.

The version 1 CPU comparison used the first 1,024 pairs per panel in the original formula ordering. Version 2 uses GPU predictions for every pair, including that subset. Score digests cover the selected rows as a contiguous little-endian float64 matrix. Each row contains the two target margins followed by 16 donor margins.

6. To regenerate the paper, run `python render.py` and `python editable.py` in the repository root. The renderer reads the results and draws four figures. The prose and Markdown tables need checking when recomputing results. Figure PNG export uses Poppler's pdftoppm. The reference PDF uses Windows Georgia and Calibri fonts. Liberation 2 fonts on Linux are the fallback. Figure 2 requires the two archive evaluations or the distributed estimates file.

## Data dictionary

| Files under results/ | Contents |
| --- | --- |
| A_selection.json, B_selection.json | Selection counts and ordered row and identity digests for each panel |
| controlled_counts.csv | Frequencies of decision vectors grouped by panel and exposure. Divide scores by 24 |
| decision_counts.csv, mist_counts.csv | Joint frozen comparison and full MIST frequencies by panel and overlap count. Divide scores by 12 and 4 respectively |
| frozen.csv, coverage.json, fold_overlap.json | Matched estimates, coverage counts, score file hashes and connectivity screen |
| runtime_counts.csv, runtime.csv, gpu_provenance.json | Original CPU and GPU comparison, additional pairs, environment and job hashes |
| open_replication.csv, curve_*.csv | First public replication and post hoc checkpoints, including within-formula contrasts |
| pair_scores.csv.gz | Local output of audit.py --export for block analysis. Excluded from distribution |
| estimates.csv, seeds.csv | Formula means by exposure, sensitivity subset, model, and individual seed. Proportions use a 0 to 1 scale. Contrasts are signed |
| sensitivity.csv | Primary formula bootstrap and alternate mass-block intervals |
| A_comparisons.csv, B_comparisons.csv | Training-only, count, bit-frequency, soft Tanimoto, zero-input and candidate-window diagnostics |
| A_pairwise.csv, B_pairwise.csv | Pairwise-loss ablation with contrasts against the primary model |
| external_selection.json | External sample, candidate counts, verification and exclusions |
| external.csv, pair_external.csv | Fingerprint and pairwise ensembles on selected MassSpecGym 1.5 queries, including expected ranks under uniform tie breaks |
| weights.sha256 | Reference digests of the 36 locally fitted weight files, regenerated from the controlled training scripts |

In the controlled results, `neither` and `both` refer to the two identities' participation in fitting. The `one` arm averages both assignments. The scaffold analysis requires both nonempty Murcko scaffolds to be absent in all three relevant fitting splits. `constant` counts strictly same-sign margins, and `order` compares the two margins with half credit for a tie. In the separate mass-window stress test, ranks use mean tie rank and top 1 means a unique winner. The external evaluation uses expected credit over ties instead.

## Scope

The study is a preprint by tensorhydra. The [published version 2](https://github.com/kelvinweijun/enveda-casmi-2026/releases/tag/spectrum-centering-v2) is preserved byte for byte in this repository. The standalone code adds checkpoint downloads and inference without retraining. The published manuscript retains its original archival references. See [version history](version-2.md) for the full GPU comparison.

The local plans preceded their respective scoring runs but have no third-party registration timestamp. The original retrospective pilot motivated the study. The primary panels exclude its identities. Confidence intervals condition on trained models and the realized donor pools. The supplementary analyses explore possible mechanisms and transfer. Absolute performance on the external sample is modest. This work has not been independently replicated or submitted for review.
