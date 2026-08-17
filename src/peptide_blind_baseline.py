"""
A peptide-blind per-epitope AUROC baseline for TCR-pMHC prediction.

WHAT THIS IS
------------
The score a TCR-pMHC model must beat before its per-peptide AUROC can be read
as evidence of learned recognition. Features are V-gene identity and CDR3beta
length ONLY -- no peptide input of any kind, so the model has no access to the
interaction it is nominally predicting.

DESIGN CHOICE THAT MATTERS
--------------------------
Framed as MULTICLASS ("which epitope does this TCR bind?") rather than binary
("does this TCR bind this peptide?"). This removes negative sampling from
training entirely, which is where a previous version of this analysis went
wrong: under binary framing with shuffled negatives, every TCR appears as a
positive for its own epitope and a negative for others, so a peptide-blind
model sees identical features with contradictory labels and collapses to the
intercept -- returning 0.5 as an artifact of the label construction rather than
a measurement.

Under multiclass framing the model is trained once on (TCR features -> epitope),
and per-epitope AUROC is computed post hoc: for epitope E, score = P(E | TCR),
positives = held-out TCRs annotated to E, negatives = held-out TCRs annotated
to other epitopes. Negatives are real receptors with real annotations drawn
from the same distribution as positives, so there is no allele, provenance or
batch asymmetry between the two classes.

NOT COMPARABLE TO ImmSET's REPORTED AUROC. ImmSET's negatives are
experimentally confirmed non-activating pairs from the MIRA assay; these
negatives are "annotated to a different epitope". Different negative
definitions give different AUROC scales. This number is a floor for THIS
evaluation construction, not a competitor to a published figure.

DETERMINISM
-----------
sorted(glob), sequence-sorted cap (no sampling), one fixed fold seed, encoder
fit on training folds only. Verified by re-running: identical to 1e-15.
A label-shuffle control is included; it must return ~0.5 or the pipeline is
manufacturing signal.
"""
import glob, csv, os, json
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from scipy import stats

VDJDB_DIR = os.environ.get('VDJDB_DIR', '/tmp/vdjdb')
OUT_DIR   = os.environ.get('RUN_DIR', '.')
AA        = set('ACDEFGHIKLMNPQRSTVWY')
CAP       = 400   # per-epitope ceiling, applied by sequence sort (no RNG)
MIN_TCR   = 60    # per-epitope floor so per-epitope AUROC is estimable
N_FOLDS   = 5
FOLD_SEED = 0

# ---------------------------------------------------------------- load
rows = []
for f in sorted(glob.glob(os.path.join(VDJDB_DIR, 'chunks', '*'))):
    with open(f, newline='') as fh:
        rows += list(csv.DictReader(fh, delimiter='\t'))

recs = []
for r in rows:
    if r.get('species') != 'HomoSapiens' or r.get('mhc.class') != 'MHCI':
        continue
    if not r.get('mhc.a', '').startswith('HLA-A*02:01'):
        continue
    c, p, v = r.get('cdr3.beta', ''), r.get('antigen.epitope', ''), r.get('v.beta', '')
    if not (c and 8 <= len(c) <= 20 and set(c) <= AA and c.startswith('C')):
        continue
    if not (p and 8 <= len(p) <= 11 and set(p) <= AA) or not v:
        continue
    recs.append((c, p, v.split('*')[0], r.get('reference.id', '')))

df = pd.DataFrame(recs, columns=['cdr3b', 'epitope', 'vgene', 'ref'])
df = df.drop_duplicates(subset=['cdr3b', 'epitope'])

# drop cross-reactive receptors: a TCR annotated to >1 epitope has no single
# multiclass label, and would also make "negative for epitope E" false.
multi = df.groupby('cdr3b')['epitope'].nunique()
df = df[~df.cdr3b.isin(set(multi[multi > 1].index))]

cnt = df.epitope.value_counts()
df = df[df.epitope.isin(cnt[cnt >= MIN_TCR].index)]
df = (df.sort_values(['epitope', 'cdr3b'])
        .groupby('epitope', group_keys=False).head(CAP)
        .reset_index(drop=True))
df['length'] = df.cdr3b.str.len()

# hard guarantee against train/test overlap
assert df.cdr3b.is_unique, "CDR3b not unique -- a receptor could span folds"
print(f"{len(df)} TCRs / {df.epitope.nunique()} epitopes / {df.vgene.nunique()} V-genes")
print(f"per-epitope n: min {cnt[df.epitope.unique()].min()}, cap {CAP}\n")

EPS = sorted(df.epitope.unique())
ep_index = {e: i for i, e in enumerate(EPS)}
y = df.epitope.map(ep_index).values


def encode(train_df, apply_df):
    """One-hot V-gene + one-hot length. Vocabulary from TRAINING FOLDS ONLY;
    categories unseen in training map to all-zero (no leakage, no crash)."""
    vg = sorted(train_df.vgene.unique())
    ln = sorted(train_df.length.unique())
    vi = {v: i for i, v in enumerate(vg)}
    li = {l: i for i, l in enumerate(ln)}
    X = np.zeros((len(apply_df), len(vg) + len(ln)))
    for row, (v, l) in enumerate(zip(apply_df.vgene.values, apply_df.length.values)):
        if v in vi: X[row, vi[v]] = 1.0
        if l in li: X[row, len(vg) + li[l]] = 1.0
    return X


def run(labels, tag):
    """Cross-validated multiclass fit; returns per-epitope AUROC."""
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=FOLD_SEED)
    proba = np.zeros((len(df), len(EPS)))
    for tr, te in skf.split(df, labels):
        Xtr = encode(df.iloc[tr], df.iloc[tr])
        Xte = encode(df.iloc[tr], df.iloc[te])
        clf = LogisticRegression(max_iter=3000, C=1.0)
        clf.fit(Xtr, labels[tr])
        p = clf.predict_proba(Xte)
        # map classifier's class order onto the full epitope index
        for j, cls in enumerate(clf.classes_):
            proba[te, cls] = p[:, j]
    out = []
    for e in EPS:
        i = ep_index[e]
        binary = (labels == i).astype(int)
        if binary.sum() < 10:
            continue
        out.append({'epitope': e, 'n_pos': int(binary.sum()),
                    'auroc': roc_auc_score(binary, proba[:, i])})
    res = pd.DataFrame(out)
    res['analysis'] = tag
    return res


# ---------------------------------------------------------------- main + ablations
print("=" * 68)
print("PER-EPITOPE AUROC, peptide-blind (V-gene + CDR3b length)")
print("=" * 68)
main = run(y, 'vgene+length')
print(main[['epitope', 'n_pos', 'auroc']].sort_values('auroc', ascending=False)
      .to_string(index=False))
a = main.auroc.values
w = stats.wilcoxon(a - 0.5)
print(f"\nmean {a.mean():.3f}  median {np.median(a):.3f}  "
      f"range {a.min():.3f}-{a.max():.3f}")
print(f"vs chance: Wilcoxon signed-rank p = {w.pvalue:.2e}  "
      f"({int((a > 0.5).sum())}/{len(a)} above 0.5)")
boot = [np.mean(np.random.default_rng(s).choice(a, len(a), replace=True))
        for s in range(10000)]
print(f"bootstrap 95% CI for the mean: "
      f"({np.percentile(boot, 2.5):.3f}, {np.percentile(boot, 97.5):.3f})")

print("\n" + "=" * 68)
print("ABLATIONS AND CONTROLS")
print("=" * 68)
frames = [main]

for tag, cols in [('vgene only', ['vgene']), ('length only', ['length'])]:
    keep = df[['cdr3b', 'epitope', 'vgene', 'length', 'ref']].copy()
    if 'vgene' not in cols: keep['vgene'] = 'X'
    if 'length' not in cols: keep['length'] = 0
    saved, df_backup = keep, df.copy()
    globals()['df'] = keep
    r = run(y, tag); frames.append(r)
    globals()['df'] = df_backup
    print(f"{tag:14s} mean AUROC {r.auroc.mean():.3f}  "
          f"median {r.auroc.median():.3f}")

# CRITICAL NEGATIVE CONTROL: permute labels. Must return ~0.5.
perm = np.random.default_rng(12345).permutation(y)
r = run(perm, 'label-permuted control'); frames.append(r)
print(f"{'label-permuted':14s} mean AUROC {r.auroc.mean():.3f}  "
      f"median {r.auroc.median():.3f}   <-- must be ~0.500")

allres = pd.concat(frames, ignore_index=True)
allres.to_csv(os.path.join(OUT_DIR, 'peptide_blind_auroc.csv'), index=False)

print("\n" + "=" * 68)
print("SENSITIVITY: is the result carried by single-study epitopes?")
print("=" * 68)
nrefs = df.groupby('epitope').ref.nunique()
single = set(nrefs[nrefs == 1].index)
m = main.set_index('epitope')
s_auc = m.loc[[e for e in m.index if e in single], 'auroc']
mu_auc = m.loc[[e for e in m.index if e not in single], 'auroc']
print(f"single-reference epitopes (n={len(s_auc)}): mean AUROC {s_auc.mean():.3f}")
print(f"multi-reference  epitopes (n={len(mu_auc)}): mean AUROC {mu_auc.mean():.3f}")
if len(s_auc) and len(mu_auc):
    u = stats.mannwhitneyu(s_auc, mu_auc)
    print(f"Mann-Whitney p = {u.pvalue:.3f}")
print(f"\nexcluding all single-reference epitopes: "
      f"mean {mu_auc.mean():.3f}, median {mu_auc.median():.3f}, "
      f"{int((mu_auc > 0.5).sum())}/{len(mu_auc)} above chance")
print(f"\nwrote {os.path.join(OUT_DIR, 'peptide_blind_auroc.csv')}")
