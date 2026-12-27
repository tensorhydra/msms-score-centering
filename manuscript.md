# Shared score offsets obscure isomer discrimination in neural MS/MS retrieval

### tensorhydra

*Correspondence   ·   tensorhydra@proton.me     /     Preprint, version 2     /     Unreviewed*

## Abstract

### Background

A molecular retrieval model can respond to a change in a tandem mass spectrum and still rank the same structure first. We queried each member of a same-formula candidate pair with its own spectrum to distinguish these two behaviors.

### Results

On 4,096 timsTOF pairs and 2,474 Orbitrap pairs held out by formula, a fingerprint network chose the same structure twice in 90.2% and 96.3% of cases. Joint assignment was correct in 70.1% and 59.9%. Subtracting the mean candidate score on 16 other spectra raised single-query accuracy by 9.52 and 5.58 percentage points. Pooled backgrounds performed similarly. Both pretrained systems scored all 6,570 pairs. After screening for training overlap, MIST gained 3.48 and 2.28 points. ICEBERG exceeded 95% raw accuracy and changed by −0.07 and +0.04 points.

Two smaller public panels showed no clear gain at 24 epochs. In a post hoc comparison at 768 updates, gains were 5.27 and 4.20 points. On 2,004 selected MassSpecGym test queries with larger lists, mean reciprocal rank rose from 0.0847 to 0.0955. The top-1 change remained uncertain.

### Contribution

The paired design quantifies how often a model orders spectra correctly while missing an individual decision. It controls training exposure and tests a shared threshold across fingerprint prediction and spectrum simulation.

### Conclusions

Report joint assignment alongside ordinary accuracy. Evaluate the scoring rule on the intended data before adopting any offset.

*Keywords   ·   Tandem mass spectrometry, isomer identification, molecular fingerprints, retrieval, score centering*

![Single-query accuracy before and after centering](figures/accuracy.png)

*Figure 1. Single-query accuracy when both candidate structures were excluded from model fitting. Lines show the paired change after subtracting a local background. Intervals are 95% formula bootstrap intervals for the change, in percentage points (pp).*

---

## 1   Background and study design

### 1.1   Prior work and motivation

Accurate precursor mass can leave multiple same-formula candidates unresolved. A strong preference for one candidate may hide sensitivity to the fragment peaks. CSI:FingerID predicts structural properties, and subsequent work modeled their statistical dependencies [1,2]. Database membership also affects CASMI rankings [3]. MassSpecGym introduced structured retrieval benchmarks [4]. A subsequent audit identified candidate shortcuts and other evaluation pitfalls [5]. Experiments on simulated multimodal spectra have also held candidates fixed while replacing a measurement with one from another molecule [6].

We hold the candidates fixed and use real spectra for both. We ask how often the margin changes in the right direction, how often the winner changes and how training exposure affects the gap. The contribution is this joint evaluation. Spectrum replacement and score adjustment have precedents.

The study began with a post hoc competition replay [7]. On 39 two-candidate queries absent from a training catalogue, a background correction changed the count of correct decisions from 19 to 24. Source and catalogue membership varied together. We therefore designed a within-source study and excluded 928 distinct connectivity keys from the earlier validation audit.

### 1.2   Two panels of measured spectra

We used only the training file of Enveda CASMI 2026 [8]. Each panel used a single instrument family, library and positive protonated adduct. We selected one spectrum per connectivity and energy, taking the first eligible file row. Eligible records had at least five listed peaks and precursor m/z between 100 and 900. Collision energies are reported in each library's native units.

| Selection or acquisition | A · enveda-180 | B · pluskal_ms2 |
| --- | ---: | ---: |
| Instrument | timsTOF | Orbitrap |
| Fit / query energy | 60 / 40 eV | 60 / 30 NCE |
| Keys at both settings before exclusions | 163,770 | 20,222 |
| Formulas with at least two eligible keys | 12,868 | 2,482 |
| Retained formulas | 4,096 | 2,474 |
| Distinct molecular connectivities | 8,192 | 4,948 |
| Median listed query peaks | 260 | 19 |

*Table 1. NCE denotes normalized collision energy. Each retained identity supplies one potential fitting spectrum and a separate query spectrum. The instruments have different energy scales.*

We ordered formulas and keys by deterministic SHA-256 hashes, taking up to 4,096 formulas and two keys per formula. Panel B excluded all selected A formulas. We checked neutral single-component structures, RDKit formula and connectivity, precursor consistency within 0.02 Da and nonidentical paired energy records. Seven B pairs lacked sufficient donors. Removing one more pair by hash order allowed equal training halves.

---

## 2   Methods

### 2.1   A controlled change in training exposure

For each panel and each of three seeds, we partitioned formulas into equal halves and fit complementary models. Both structures of a formula entered one model and neither entered the other. Two further models each saw one randomly allocated member per pair, with assignments reversed between models. Every model within a source saw the same number of training spectra. Each query remained fixed across comparisons. The complementary designs also change which other formulas are available during fitting.

The input concatenated two 1,000-bin vectors of fragment m/z and neutral loss rounded to the nearest dalton. We removed peaks within 1.5 Da of the precursor or higher, summed square-root intensities in each bin and normalized the vector to unit length. A multilayer perceptron (MLP) with a 128-unit GELU hidden layer predicted 1,024 radius-two Morgan fingerprint logits [9]. We used binary cross-entropy, AdamW (learning rate 0.003, weight decay 0.01), batches of 128 and 24 epochs. We fixed seeds 19, 43 and 71 and did not select epochs by test performance.

### 2.2   Pair ordering and the decision threshold

Let z(x) denote a vector of predicted logits. For the two candidate fingerprints f and g, we define m(x) as the score for f minus that for g. For the MLP, this gives the dot product below. Write a and b for the margins on spectra from f and g, respectively. Let H give 1 for a positive argument, 0 for a negative argument and 0.5 for zero.

> m(x) = z(x) · (f − g)                 A(t) = [ H(a − t) + H(t − b) ] / 2
> O = H(a − b)                            O is unchanged by a shared offset t.

Here A(t) is the mean accuracy of two single-spectrum decisions and O scores the joint assignment of the two spectra. A positive difference a − b favors the correct assignment. An offset between b and a then makes both decisions correct. An offset outside this interval gives the same winner twice. If a is less than b, moving the threshold between them makes both decisions wrong.

For example, margins of 3 and 1 both favor the first candidate at threshold zero. The first spectrum favors it more strongly, so joint assignment is correct. Subtracting 2 gives margins of 1 and −1 and makes both individual decisions correct. The difference between the margins remains 2.

### 2.3   Background estimation

We ranked other formulas by relative distance between pair-mean precursor masses, restricting the search to 10% within the same panel. The local threshold was the mean margin over both spectra of the eight closest other formulas. The pooled comparator used all other formulas. Both use other query spectra without using their correct candidate assignments. Formulas and the grouping of spectra by pair are known. The same donors serve each member, so an input-independent preference yields exactly 50% across a pair. A positive rescaling of a single centered margin cannot change its sign.

---

## 3   Results on held-out formulas

### 3.1   Centering changes the decision

The local analysis plan specified the change in accuracy for formulas absent from fitting as the primary outcome. We averaged decisions across seeds within each formula and resampled whole formulas 10,000 times with replacement. Both two-sided percentile intervals exceeded zero, meeting the planned replication criterion. The plan was recorded locally before scoring and was not independently preregistered.

| Measure (%) | timsTOF | Orbitrap |
| --- | ---: | ---: |
| Raw accuracy | 53.46 | 51.01 |
| Local centering | 62.98 | 56.60 |
| Pooled centering | 62.86 | 56.36 |
| Correct joint assignment | 70.05 | 59.90 |
| Same winner twice, raw | 90.17 | 96.31 |
| Same winner twice, centered | 56.32 | 57.63 |
| Fraction of pairs improved | 29.43 | 26.07 |
| Fraction of pairs worsened | 10.38 | 14.90 |

*Table 2. Each formula contributes one pair per seed. Joint assignment requires access to both spectra. It measures directional discrimination and cannot be used as single-query accuracy.*

The gains ranged from 9.42 to 9.66 pp across timsTOF seeds and 4.93 to 6.12 pp across Orbitrap seeds. A sensitivity analysis resampling 25 Da precursor blocks gave intervals of 8.96 to 10.28 pp and 4.53 to 6.59 pp. Only 10 and 21 blocks were available. All intervals condition on the fitted models and realized donor pools.

### 3.2   What training exposure changed

| Exposure per pair | Raw A / B (%) | Centered A / B (%) | Assignment A / B (%) |
| --- | ---: | ---: | ---: |
| Neither member | 53.46 / 51.01 | 62.98 / 56.60 | 70.05 / 59.90 |
| One member | 54.01 / 51.27 | 65.18 / 60.28 | 73.78 / 65.41 |
| Both members | 54.80 / 51.54 | 67.79 / 63.16 | 78.18 / 69.70 |

*Table 3. Training set size stayed fixed. One-member results average both complementary assignments.*

Exposing both structures increased joint assignment by 8.13 pp (95% interval 7.30 to 8.96) and 9.80 pp (8.64 to 10.93). Raw accuracy increased only 1.34 and 0.53 pp. With one structure exposed, local centering increased the frequency of choosing the exposed member from 51.95% to 54.57% in A and 51.50% to 53.50% in B. Centering therefore left a measurable preference for familiar candidates.

---

## 4   What explains the improvement?

### 4.1   The choice of background

Local centering exceeded pooled centering by 0.12 pp in A (95% interval −0.37 to 0.59) and 0.24 pp in B (−0.39 to 0.86). The intervals allow small advantages in either direction. We found little evidence that nearby masses were necessary. In further comparisons we subtracted the mean logit vector of the fitting spectra, the fitted bit-frequency log odds with half-count smoothing, or the model output on a zero input.

| Scoring rule, neither member exposed | A accuracy (%) | B accuracy (%) |
| --- | ---: | ---: |
| Raw logit sum | 53.46 | 51.01 |
| Mean logit per active bit | 54.48 | 51.23 |
| Probability–fingerprint soft Tanimoto | 53.97 | 50.96 |
| Subtract zero-input prediction | 55.55 | 51.97 |
| Subtract training bit log odds | 61.49 | 54.86 |
| Subtract training mean prediction | 61.03 | 54.86 |
| Subtract pooled query mean | 62.86 | 56.36 |
| Subtract matched query mean | 62.98 | 56.60 |

*Table 4. The last two methods use other unlabeled query spectra. The remaining rows can score an isolated query. Soft Tanimoto divides expected bit overlap by the corresponding expected union.*

When bit counts differed, the raw score preferred the structure with fewer active bits 77.9% of the time in A and 79.7% in B. Dividing by bit count recovered little of the gain. Bit-specific offsets appear important, although the comparisons cannot identify how much comes from prevalence, model calibration or acquisition conditions.

### 4.2   Training on the isomer comparison

After inspecting the main result, we fit 12 additional models, preserving initialization, input order and optimizer. For each training spectrum we added 0.25 times softplus of 0.5 minus its true-versus-rival margin normalized by the square root of the number of differing bits. Both structures were in the fitting half. This objective improved uncentered accuracy to 61.95% and 57.52% on unseen pairs. Local centering raised these values to 66.58% and 63.94%. Pooled centering reached 66.85% and 64.16%.

The gain from local centering fell by 4.90 pp in A relative to the original objective. In B it changed by +0.83 pp (−0.32 to 1.99). The training objective affected the magnitude of the result, and the direction varied across panels.

---

## 5   Generalization and controls

### 5.1   Changing model, scaffold and acquisition source

We evaluated two archived CASMI models [7]. FPNet compares 2,048-bit fingerprints with the output of a spectrum Transformer. GraphNet compares normalized embeddings of the spectrum and the candidate graph. For GraphNet we subtracted the mean donor score for each candidate. We could verify the weights and inference code, but the specific training exposure of these checkpoints is uncertain. These comparisons are descriptive.

![Centering effects by model and evaluation subset](figures/forest.png)

*Figure 2. Local centering minus raw accuracy in percentage points. Bars show conditional 95% formula bootstrap intervals. The last row uses a measured reference spectrum for each candidate. Its near-zero change illustrates a setting in which centering offers little benefit.*

The scaffold analysis kept formulas where both query scaffolds were nonempty and absent from the fitting half for all three seeds. The change was +9.42 pp on 2,598 A pairs and +5.03 pp on 1,784 B pairs. The cross-source model averaged logits from the six complementary models fit exclusively to the other panel. Its raw accuracies were 51.53% and 51.05%. Local centering raised them to 57.89% and 55.78%.

### 5.2   Reference matching and mass windows

Cosine similarity against reference spectra acquired at 60 eV in A and 60 NCE in B, using the same binned representation, reached 98.08% and 97.50%. This condition measures the value of having a reference for each candidate. It makes a substantially easier task than predicting a fingerprint for an unseen structure.

In an exploratory retrieval check we allowed all sampled structures in the same source whose theoretical protonated mass was within 0.5 Da of the query. Median list sizes were 58 and 24, respectively. For the original MLP, local centering raised mean reciprocal rank (MRR) from 0.133 to 0.226 in A and 0.205 to 0.277 in B. All queries had a correct candidate by construction, and the mass window is a stress test. A full identification pipeline must also retrieve the correct molecule.

---

## 6   Frozen MIST and ICEBERG comparisons

### 6.1   Inference and eligibility

We fixed an exploratory protocol after the original study. MIST [12,13] predicts a 4,096-bit Morgan fingerprint from a spectrum and its known formula. We used cosine similarity to each candidate. Even donor spectra were supplied with their own formulas. We processed one spectrum per forward pass with a 20 ppm subformula tolerance. We excluded unsupported elements, subformula grids above 250,000, an estimated distance array above 160 MB and spectra without assigned fragments.

For ICEBERG 2.1 [14,15] we used the msg_all generation and intensity checkpoints with the public inference adapter [16]. We mapped timsTOF to QTOF. Both candidates used the pair’s recorded energy in eV rounded to 5 eV, including the converted values for B. Predictions stayed fixed while measured spectra varied. We used entropy similarity [17] with the larger of 0.01 Da and 20 ppm as tolerance, retaining up to 100 predicted peaks. We ran ICEBERG on a Tesla T4 with RDKit 2025.03.6 and MIST on CPU with RDKit 2026.03.6.

We required finite margins for both targets and all 16 donors from both models. We screened out pairs with either connectivity in the union of training and validation folds of MassSpecGym v1 and v1.5 [11]. This reduces likely overlap. Actual pretraining rosters, external data and exposure to analogues remain uncertain.

### 6.2   Matched comparisons

Both models produced all 18 margins for every pair. The screen removed one of 4,096 timsTOF pairs and 767 of 2,474 Orbitrap pairs. We compared methods on the same 4,095 and 1,707 remaining pairs, respectively.

| Panel and method | Raw | Centered | Assignment | Change [95% interval] |
| --- | ---: | ---: | ---: | ---: |
| A · MLP | 53.46 | 62.98 | 70.04 | +9.52 [8.76, 10.28] |
| A · MIST | 63.71 | 67.19 | 79.95 | +3.48 [2.72, 4.26] |
| A · ICEBERG | 95.76 | 95.69 | 97.36 | −0.07 [−0.20, 0.07] |
| B · MLP | 50.99 | 56.40 | 59.15 | +5.42 [4.19, 6.67] |
| B · MIST | 67.14 | 69.42 | 80.43 | +2.28 [1.14, 3.40] |
| B · ICEBERG | 95.62 | 95.66 | 97.77 | +0.04 [−0.22, 0.31] |

*Table 5. Common pairs after the overlap screen. Accuracy and joint assignment are percentages. Changes are percentage points with paired 95% intervals. The MLP uses its formula-held-out predictions. Training data, formula inputs and scoring functions differ by method.*

The gain from centering was larger for MIST than for ICEBERG by 3.55 pp in A (95% interval 2.77 to 4.33) and 2.24 pp in B (1.07 to 3.40). These exploratory contrasts resample the within-formula difference in gains. ICEBERG picked the same winner twice in just 7.89% and 7.67% of screened pairs. Its strong baseline leaves little room to improve. The contrast cannot isolate the effect of model architecture.

---

## 6   Frozen models (continued)

### 6.3   Including all measured pairs

The first version used 1,024 pairs per panel for the ICEBERG comparison because of computing constraints. Version 2 evaluates both pretrained models on every pair in the original panels. We kept the candidate order, donor sets and exposure screen fixed. The primary MLP experiments remain unchanged.

| Panel and method | Pairs | Raw | Centered | Change [95% interval] |
| --- | ---: | ---: | ---: | ---: |
| A · MIST | 4,096 | 63.71 | 67.19 | +3.48 [2.70, 4.25] |
| A · ICEBERG | 4,096 | 95.76 | 95.69 | −0.07 [−0.21, 0.07] |
| B · MIST | 2,474 | 69.38 | 71.34 | +1.96 [1.07, 2.87] |
| B · ICEBERG | 2,474 | 95.75 | 95.78 | +0.03 [−0.15, 0.22] |

*Table 6. All pairs before the training-overlap screen. Raw and centered values are single-query accuracies in percent. The intervals describe paired changes in percentage points. All 13,140 candidates received ICEBERG predictions.*

### 6.4   Checking the original and additional pairs

We separated the screened pairs used in version 1 from those newly evaluated with ICEBERG. The additional 3,071 timsTOF pairs and 1,000 Orbitrap pairs showed changes of −0.06 and −0.10 pp. Both intervals included zero. The added pairs share donors and experimental sources with the initial sample.

![ICEBERG centering by sample and runtime](figures/frozen.png)

*Figure 3. ICEBERG accuracy change in percentage points on screened pairs. Bars show 95% formula bootstrap intervals. The first two rows use the same pairs. The final row combines the two GPU subsets. The estimates are correlated.*

For the original screened pairs, CPU and GPU runs agreed on 98.39% and 98.94% of raw single-query decisions. After centering, agreement was 98.54% and 99.08%. The hardware, RDKit and PyTorch versions and batch sizes changed together. We cannot attribute individual differences to any one factor. Neither run established an improvement from centering the ICEBERG entropy score.

---

## 7   Public replication and training duration

### 7.1   A fixed epoch count gives a null result

Using only the MassSpecGym 1.5 training partition [11], we repeated the MLP experiment from scratch with protonated Orbitrap spectra at recorded settings 20 and 60 (query and fit, panel C) and QTOF at 20 and 40 (D). We retained one pair per eligible formula with the same mass, structure, peak and donor checks, requiring a usable subprecursor fragment. Each panel also supplied 1,024 query-setting calibration spectra, one per other formula, disjoint from the fit and test formulas. This comparison uses no competition inputs. The underlying libraries can share chemistry.

| Panel | Pairs | Updates in 24 epochs | Raw (%) | Centered (%) | Change in pp [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| C | 822 | 168 | 50.16 | 50.71 | +0.55 [−1.42, 2.47] |
| D | 262 | 72 | 50.38 | 49.55 | −0.83 [−4.07, 2.42] |

*Table 7. Three complementary splits per panel. Joint assignment was 49.37% in C and 51.46% in D. The initial replication showed little directional discrimination.*

### 7.2   Following the same models over time

After observing these results we chose the four update counts implied by the original 24-epoch runs. We reran the same initializations and splits, recording all four checkpoints. Every run reproduced its panel’s original aggregate estimates at 24 epochs.

![Learning trajectories](figures/curves.png)

*Figure 4. Change in accuracy after local centering in percentage points, with conditional 95% intervals. Points are equally spaced by checkpoint. A and B use competition data. C and D use public training-fold data.*

At 768 updates, joint assignment reached 66.12% in C and 63.80% in D. Local centering improved accuracy by 5.27 pp (3.77 to 6.73) and 4.20 pp (1.78 to 6.55). The change in gain from 72 to 768 updates was +4.83 pp (2.33 to 7.28) and +5.03 pp (1.72 to 8.33). Subtracting a fixed calibration mean at 768 updates gave gains of 4.34 pp (2.90 to 5.78) and 3.44 pp (1.15 to 5.73). These post hoc trajectories suggest a dependence on training duration. They cannot establish an optimal stopping rule.

---

## 8   A test on larger candidate lists

### 8.1   External evaluation

We fixed a follow-up plan after the paired analysis and before scoring MassSpecGym 1.5 [4,5]. From 14,066 protonated test spectra, we retained Orbitrap or QTOF spectra at m/z 100 to 900 with at least five listed peaks and usable fragment intensity. We excluded pilot identities and both training panels' formulas and identities. We required a supplied formula list with at least two entries containing the target SMILES and chose one spectrum per formula in hashed identifier order.

One connectivity key appeared with two formulas. A pre-scoring check of all 2,031 selected records removed two structure-key disagreements and six precursor errors above 0.02 Da without replacement. The remaining 2,023 spectra formed the donor pool. We scored 2,004 queries with 16 other spectra from the same instrument family within 10% precursor mass. Of these, 1,725 were Orbitrap and 279 QTOF. Candidate counts ranged from 2 to 256, with median 256.

We averaged logits from the six complementary models per training source, weighting all 12 models equally. Local centering used the 16 nearest eligible donors. The pooled mean used all other spectra in the same instrument family. We kept all supplied candidates and scored the exact target entry, averaging over uniform tie breaks. These custom conditions differ from the official benchmark protocol.

| Objective and scoring | Top 1 (%) | Top 10 (%) | MRR |
| --- | ---: | ---: | ---: |
| Uniform random order | 2.44 | 17.11 | 0.0770 |
| Fingerprint · raw | 2.76 | 18.74 | 0.0847 |
| Fingerprint · training mean | 2.90 | 18.56 | 0.0834 |
| Fingerprint · pooled | 3.20 | 21.33 | 0.0943 |
| Fingerprint · local | 3.27 | 21.55 | 0.0955 |
| Pairwise · raw | 3.49 | 20.54 | 0.0957 |
| Pairwise · training mean | 3.74 | 22.18 | 0.1011 |
| Pairwise · pooled | 4.31 | 24.56 | 0.1145 |
| Pairwise · local | 4.38 | 24.72 | 0.1144 |

*Table 8. One query per test formula. MRR averages the reciprocal of the target rank over the complete list. The pairwise analysis was added after the first external evaluation.*

Local centering increased MRR by 0.0108 (95% interval 0.0026 to 0.0191) for the original model and 0.0187 (0.0089 to 0.0286) for the pairwise variant. The original model's top-10 gain was 2.81 pp (1.07 to 4.52). Changes in top-1 accuracy were 0.51 pp (−0.39 to 1.42) and 0.89 pp (−0.20 to 1.98), respectively. Absolute identification rates stayed low.

---

## 9   Discussion

### 9.1   A model can discriminate without changing its winner

For most pairs, the original models chose a single structure for both spectra. Assignment accuracy nevertheless exceeded chance on both panels. The model often moved the margin in the right direction while leaving both scores on the same side of the decision threshold. Centering revealed some of that signal. The algebra also explains the losses in Table 2. Centering cannot fix a reversed ordering, and moving a threshold into a reversed pair can turn one correct answer into two errors.

This distinction changes the interpretation of the pilot. Near-chance single-query accuracy in unfamiliar chemistry alone does not establish that a model ignored the spectrum. The controlled models had measurable directional discrimination even with neither structure exposed. Conversely, a high score on familiar structures cannot establish transfer to new chemistry.

### 9.2   What to use in practice

The raw logit sum corresponds to an independent Bernoulli fingerprint score up to a query-specific constant. It can reward a candidate for common bits or penalize one for additional rare bits. Centering changes this scoring rule. Like earlier logit adjustments [10], it affects the decision after fitting. Its success here does not prove it estimates a chemical prior or supplies calibrated probabilities.

For batch retrieval, the pooled mean is a useful comparison because it avoids nearest-neighbor search. On MassSpecGym, the MRR advantage of local over pooled centering was 0.0012 (−0.0041 to 0.0066) for the original model and −0.0001 (−0.0057 to 0.0054) for the pairwise variant. Neither result establishes statistical equivalence. For single-query deployment, estimate an offset on a separate calibration collection. Training-only centering delivered weaker and inconsistent external results here.

### 9.3   Limitations

The paired design balances candidate identities deliberately. It excludes singleton formulas, uses a restricted adduct and concentrates on structures with multiple collision energies. The two libraries also differ in chemistry, spectral density and acquisition. Their difference cannot isolate an instrument effect. Shared donors and overlapping fitting sets induce dependence across formulas. Our intervals omit training-population uncertainty. Exploratory comparisons were not multiplicity adjusted.

Thresholds estimated on the evaluation batch use other spectra, and our formula pairing assumes known group membership. The disjoint calibration comparison addresses this issue only on the two smaller panels. Intervals are conditional on fixed model fits, split choices and donor sets. The two frozen systems use different information from each other and from the controlled networks.

## 10   Conclusions

A useful diagnostic is to report single-query accuracy, the fraction of unchanged winners and joint assignment together. A large gap motivates testing a score adjustment against a pooled or fixed calibration background. The next prospective test should fix that background before acquisition and retain queries whose true structure is missing from the candidate database.

---

## Reproducibility and declarations

### Availability of data and materials

The [study repository](https://github.com/kelvinweijun/enveda-casmi-2026/tree/spectrum-centering-v2/spectrum-study) contains code, aggregate results, input digests, analysis plans and decision counts. The frequency tables allow recomputation of controlled means and matched comparisons without access to spectra. Grouping the observations changes the order of draws in a finite bootstrap. Full input-level replication of A and B requires access to the competition training file under Kaggle’s terms [8]. We do not redistribute that file. Panels C and D run directly from the public MassSpecGym snapshot [11].

### Software and analysis record

Local experiments used Python 3.11, PyTorch 2.8.0 and RDKit 2026.03.6. The full ICEBERG run used Python 3.13, PyTorch 2.11.0 and RDKit 2025.03.6 on Kaggle. We trained 24 exposure models and 12 pairwise models on A and B, followed by 12 public replication models and 24 training trajectories. The trajectories reuse seeds and splits. Their checkpoints are correlated. The analysis plans are local records without independent registration timestamps.

### Version history

This preprint supersedes [version 1](https://github.com/kelvinweijun/enveda-casmi-2026/releases/tag/spectrum-centering-v1). Only the frozen-model comparison was expanded. The original CPU estimates are retained as a sensitivity analysis. All displayed intervals are pointwise. Reordering the frequency tables can change the last digits of bootstrap endpoints.

### Author and contributions

tensorhydra is the sole organisational author. No institutional affiliation or additional contributors are listed. Correspondence may be addressed to tensorhydra@proton.me.

### Funding and competing interests

This study received no funding. The author declares no competing interests.

### Ethics and consent

The work analysed molecular structures and existing mass spectra. It involved no recruitment, intervention or publication of personal information. Ethics approval and consent to participate or publish are inapplicable to this analysis.

### Acknowledgements and use of artificial intelligence

OpenAI Codex assisted with study design, programming, model evaluation, statistical analysis, literature searches, writing and figure preparation. The study used existing experimental data and public model implementations. This preprint has not undergone peer review.

---

## References

1. Dührkop K et al. [Searching molecular structure databases with tandem mass spectra using CSI:FingerID.](https://doi.org/10.1073/pnas.1509788112) Proceedings of the National Academy of Sciences, 2015.

2. Ludwig M et al. [Bayesian networks for mass spectrometric metabolite identification via molecular fingerprints.](https://doi.org/10.1093/bioinformatics/bty245) Bioinformatics, 2018.

3. Blaženović I et al. [Comprehensive comparison of in silico MS/MS fragmentation tools of the CASMI contest: database boosting is needed to achieve 93% accuracy.](https://doi.org/10.1186/s13321-017-0219-x) Journal of Cheminformatics, 2017.

4. Bushuiev R et al. [MassSpecGym: A benchmark for the discovery and identification of molecules.](https://arxiv.org/abs/2410.23326) NeurIPS, 2024.

5. Liu H et al. [MassSpecGym in the Wild: Uncovering and Correcting Evaluation Pitfalls in AI-Driven Molecule Discovery.](https://arxiv.org/abs/2606.19624) Preprint, 2026.

6. Gao B et al. [Robust Small-Molecule Identification from Incomplete, Degraded, and Inconsistent Spectra: Multimodal Mixed-Condition Training Using Simulated Spectra.](https://arxiv.org/abs/2609.14360) Preprint, 2026.

7. Varianceofx. [CASMI 2026 research archive](https://github.com/kelvinweijun/enveda-casmi-2026/tree/d45cdbc7de263435e8abf2e4480f61f28242a6a3) and [model checkpoints](https://huggingface.co/tensorhydra/enveda-casmi-2026-checkpoints/tree/3c9312ff13d19388a8c876dfa493ac322bd35555). Competition artifacts, 2026.

8. Enveda. [CASMI 2026 – Molecule ID From Mass Spectra.](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/data) Kaggle training data, 2026.

9. Rogers D, Hahn M. [Extended-Connectivity Fingerprints.](https://doi.org/10.1021/ci100050t) Journal of Chemical Information and Modeling, 2010.

10. Menon AK et al. [Long-tail learning via logit adjustment.](https://arxiv.org/abs/2007.07314) ICLR, 2021.

11. Bushuiev R et al. [MassSpecGym 1.5 spectral table and formula candidate lists.](https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/tree/018a9542378725cf5620423f930608730c36dd8c) Dataset snapshot 018a9542.

12. Goldman S et al. [Annotating metabolite mass spectra with domain-inspired chemical formula transformers.](https://doi.org/10.1038/s42256-023-00708-3) Nature Machine Intelligence. 2023, 5, 965–979.

13. Heirman J. [MassSpecGym MIST dataset and model weights.](https://doi.org/10.5281/zenodo.11580401) Zenodo, version 2, 2024. [Implementation at 16b4438.](https://github.com/Janne98/mist/tree/16b44380097c658f36a4e6043a63988f47abf9ce)

14. Wang R et al. [Neural spectral prediction for structure annotation with tandem mass spectrometry.](https://doi.org/10.1038/s41592-026-03376-4) Nature Methods, 2026.

15. Coley Research Group. [ms-pred, ICEBERG 2.1.](https://github.com/coleygroup/ms-pred/tree/708148c2a8eb0c32120644436fefd2fe90cd2214) Source revision 708148c.

16. ahmedberatozer. [CASMI26 ICEBERG.](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-iceberg) Offline model package and scoring adapter. Kaggle, 2026.

17. Li Y et al. [Spectral entropy outperforms MS/MS dot product similarity for small-molecule compound identification.](https://doi.org/10.1038/s41592-021-01331-z) Nature Methods, 2021.
