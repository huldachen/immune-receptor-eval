"""
Does the TCR-pMHC setting contain a nuisance variable of the same class as
mutation-count in the antibody benchmark?

Deliberately model-free and split-free: no training, no negative sampling, no
seeds. Pure association statistics between epitope identity and features that
carry NO interaction information -- CDR3beta length and V-gene identity.

If epitope identity is substantially predictable from these alone, then a model
scoring TCR-pMHC pairs can score well while encoding receptor plausibility
rather than recognition -- the precondition for the granularity effect.
"""
import glob, csv, os, collections
import numpy as np, pandas as pd
from scipy import stats

VDJDB_DIR = os.environ.get('VDJDB_DIR', '/tmp/vdjdb')
AA = set('ACDEFGHIKLMNPQRSTVWY')

rows = []
for f in sorted(glob.glob(os.path.join(VDJDB_DIR, 'chunks', '*'))):
    with open(f, newline='') as fh:
        rows += list(csv.DictReader(fh, delimiter='\t'))

recs = []
for r in rows:
    if r.get('species') != 'HomoSapiens' or r.get('mhc.class') != 'MHCI': continue
    if not r.get('mhc.a', '').startswith('HLA-A*02:01'): continue
    c, p, v = r.get('cdr3.beta',''), r.get('antigen.epitope',''), r.get('v.beta','')
    if not (c and 8 <= len(c) <= 20 and set(c) <= AA and c.startswith('C')): continue
    if not (p and 8 <= len(p) <= 11 and set(p) <= AA): continue
    if not v: continue
    recs.append((c, p, v.split('*')[0]))

df = pd.DataFrame(recs, columns=['cdr3b','epitope','vgene']).drop_duplicates(subset=['cdr3b','epitope'])
m = df.groupby('cdr3b')['epitope'].nunique()
df = df[~df.cdr3b.isin(set(m[m>1].index))]
cnt = df.epitope.value_counts()
df = df[df.epitope.isin(cnt[cnt>=60].index)].copy()
# Cap per epitope, deterministically (sorted by sequence, no RNG), so a single
# deeply-sequenced study cannot dominate the association statistics.
CAP = 400
df = (df.sort_values(['epitope','cdr3b'])
        .groupby('epitope', group_keys=False).head(CAP).copy())
df['len'] = df.cdr3b.str.len()
print(f"{len(df)} unique TCR-epitope pairs, {df.epitope.nunique()} epitopes, "
      f"{df.vgene.nunique()} V-genes\n")

def cramers_v(a, b):
    ct = pd.crosstab(a, b).values
    chi2 = stats.chi2_contingency(ct, correction=False)[0]
    n = ct.sum(); r, k = ct.shape
    return np.sqrt((chi2/n) / (min(r-1, k-1)))

def norm_mi(a, b):
    """Mutual information I(a;b) / H(b), i.e. fraction of epitope entropy explained."""
    ct = pd.crosstab(a, b).values.astype(float); n = ct.sum()
    pxy = ct/n; px = pxy.sum(1, keepdims=True); py = pxy.sum(0, keepdims=True)
    nz = pxy > 0
    mi = (pxy[nz] * np.log2(pxy[nz] / (px @ py)[nz])).sum()
    hy = -(py[py>0] * np.log2(py[py>0])).sum()
    return mi/hy

print("How much of EPITOPE IDENTITY is recoverable from interaction-free features?")
for name, col in [('V-gene alone', df.vgene), ('CDR3b length alone', df.len)]:
    v = cramers_v(col, df.epitope); nmi = norm_mi(col, df.epitope)
    chi2, p, dof, _ = stats.chi2_contingency(pd.crosstab(col, df.epitope).values, correction=False)
    print(f"  {name:20s} Cramer's V = {v:.3f}   NMI = {100*nmi:5.1f}% of epitope entropy   "
          f"chi2 p = {p:.1e}")
comb = df.vgene + '|' + df.len.astype(str)
v = cramers_v(comb, df.epitope); nmi = norm_mi(comb, df.epitope)
print(f"  {'V-gene x length':20s} Cramer's V = {v:.3f}   NMI = {100*nmi:5.1f}% of epitope entropy")

print("\nPer-epitope V-gene concentration (top V-gene share):")
sh = df.groupby('epitope').vgene.agg(lambda s: s.value_counts(normalize=True).iloc[0])
top = df.groupby('epitope').vgene.agg(lambda s: s.value_counts().index[0])
out = pd.DataFrame({'top_vgene': top, 'share': sh.round(3),
                    'n': df.groupby('epitope').size()}).sort_values('share', ascending=False)
print(out.head(8).to_string())
print(f"\n  median top-V-gene share across 28 epitopes: {sh.median():.3f}")
print(f"  background: most common V-gene overall = {df.vgene.value_counts(normalize=True).iloc[0]:.3f}")
