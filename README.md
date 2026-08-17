# Interaction-free confounds in immune receptor ML

Two small, self-contained analyses on the same question: **how much of an
apparent binding-prediction result is available without modelling the
interaction at all?**

## 1. `make_figure_a.py` — antibody, metric granularity

Reads committed result files from
[antibody-plm-benchmark](https://github.com/huldachen/antibody-plm-benchmark).
Holding one 1,266-variant trastuzumab/HER2 pool, one set of zero-shot scores,
and one ranking procedure fixed, and changing **only** which variants count as
positive:

| positive set | n | MutCount | ESM-2 | AbLang | AntiBERTy |
|---|---|---|---|---|---|
| binds at all | 420 | 0.634 | 0.561 | 0.565 | 0.550 |
| top-decile affinity | 42 | 0.723 | 0.506 | 0.449 | 0.438 |
| beats parent Kd | 5 | 0.684 | 0.310 | 0.264 | 0.366 |

All three PLMs decline monotonically and cross below chance; the mutation
counter does not. At the fixed n=42 tier, mutation count enriches at
p = 3.2e-7 and every PLM sits at p >= 0.45, with precision@30 of 0.000.

## 2. `bridge_confound.py` — TCR-pMHC, germline plausibility

Tests whether the precondition for that effect exists in a different receptor
system. **Model-free by design**: no training, no train/test split, no negative
sampling, no random seed. Pure association statistics between epitope identity
and features carrying zero interaction information.

Public VDJdb HLA-A\*02:01, 6,282 unique TCR-epitope pairs, 28 epitopes,
deterministically capped at 400 per epitope:

| interaction-free feature | Cramer's V | share of epitope entropy |
|---|---|---|
| V-gene identity | 0.344 | 27.8% |
| CDR3b length | 0.195 | 6.7% |
| V-gene x CDR3b length | 0.497 | **47.0%** |

Leave-one-epitope-out range 44.3-48.7%; 44.3% excluding the single-study
epitope. So roughly half the information about which peptide a TCR recognizes
is available before the peptide is considered.

## 3. `peptide_blind_baseline.py` — the number a TCR model must beat

Fits the confound above as an actual classifier and reports per-epitope AUROC.
Multinomial logistic regression on one-hot V-gene and CDR3b length, **no peptide
input**, 5-fold cross-validated over the same 6,282 TCRs.

| features | mean per-epitope AUROC |
|---|---|
| V-gene x CDR3b length | **0.788** (median 0.779, range 0.676-0.989) |
| V-gene only | 0.771 |
| CDR3b length only | 0.605 |
| **labels permuted (control)** | **0.487** |

All 28 epitopes above chance (Wilcoxon p = 7.4e-9, bootstrap 95% CI
0.763-0.814). Single-reference epitopes score no differently from
multi-reference ones (0.785 vs 0.789, p = 0.38). Deterministic: two independent
runs agree to 0.0.

**This is not comparable to any published per-peptide AUROC.** The construction
is 28-way discrimination among seen epitopes with annotation-based negatives,
which is substantially easier than scoring arbitrary TCR-peptide pairs against
assay-confirmed non-activating negatives, and cross-reactive receptors were
dropped to make the multiclass label well-defined. The point is that a number in
this range is reachable with no interaction information, so per-peptide AUROC
should be reported against a peptide-blind control computed on the same split
with the same negatives.

Framed as multiclass on purpose. Under a binary framing with shuffled negatives,
every TCR is a positive for its own epitope and a negative for others, so a
peptide-blind model sees identical features with contradictory labels and
returns 0.5 as an artifact of the label construction rather than a measurement.

## Why these together

The confounding *variable* does not transfer between systems — distance from
parent is undefined without a parent sequence. The *procedure* does: name a
feature computable without the interaction, measure how much of the label it
explains, and report model performance against it. In the antibody library that
variable is mutation count; in TCR-pMHC it is germline plausibility.

A worked negative example is part of the point. Extending this to TCR-pMHC I
first assumed peptide edit distance was the operative confound. In any subset
large enough to estimate per-peptide AUROC on public data it has almost no
variance to control for (25 of 28 epitopes sit >=4 edits from their nearest
neighbour), so the assumed variable was inert and the operative one had to be
re-derived.

## Reproducing

```
git clone --depth 1 https://github.com/antigenomics/vdjdb-db.git /tmp/vdjdb
pip install pandas numpy scipy python-Levenshtein matplotlib
python3 bridge_confound.py            # TCR association statistics
python3 peptide_blind_baseline.py     # TCR baseline classifier + controls
python3 make_figure_a.py              # antibody figure
python3 make_figure_b.py              # baseline figure
```

`bridge_confound.py` uses no seeds at all; the per-epitope cap sorts by sequence
rather than sampling. `peptide_blind_baseline.py` uses a single fixed fold seed
and is verified deterministic across runs. Both assert CDR3b uniqueness so a
receptor cannot span train and test.
