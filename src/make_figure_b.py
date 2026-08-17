"""Single-panel figure: peptide-blind per-epitope AUROC and its controls."""
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd, numpy as np, os
R=os.path.join(os.path.dirname(__file__),'..','results')
F=os.path.join(os.path.dirname(__file__),'..','figures')

plt.rcParams['font.family']='sans-serif'
plt.rcParams['font.sans-serif']=['Carlito','Calibri','DejaVu Sans']
plt.rcParams['axes.unicode_minus']=False
BLUE,ORANGE,RED,GREY='#4C72B0','#DD8452','#C44E52','#8C8C8C'

d = pd.read_csv(os.path.join(R,'peptide_blind_auroc.csv'))
ORDER = ['vgene+length','vgene only','length only','label-permuted control']
LBL   = ['V-gene ×\nCDR3β length','V-gene\nonly','CDR3β length\nonly','labels\npermuted']
COL   = [ORANGE, BLUE, GREY, RED]

fig, ax = plt.subplots(figsize=(6.6, 3.2))
fig.subplots_adjust(bottom=0.24, top=0.88, left=0.13, right=0.97)
rng = np.random.default_rng(0)
ax.axhline(0.5, color='k', ls='--', lw=.9, alpha=.65)
for i,(a,c) in enumerate(zip(ORDER,COL)):
    v = d[d.analysis==a].auroc.values
    ax.scatter(rng.normal(i,.075,len(v)), v, s=17, color=c, alpha=.85,
               edgecolor='white', linewidth=.4, zorder=3)
    ax.plot([i-.26,i+.26],[v.mean()]*2, color=c, lw=2.4, zorder=4)
    ax.text(i, 1.035, f'{v.mean():.3f}', ha='center', fontsize=8.2,
            color=c, fontweight='bold')
ax.set_xticks(range(4)); ax.set_xticklabels(LBL, fontsize=8.2)
ax.set_ylabel('per-epitope AUROC', fontsize=9)
ax.set_ylim(0.36, 1.06); ax.set_xlim(-.55, 3.55)
ax.set_title('Peptide-blind baseline: 28 held-out epitopes, no peptide input',
             fontsize=9.8, fontweight='bold')
ax.text(3.5, .53, 'chance', fontsize=7, ha='right')
for s in ('top','right'): ax.spines[s].set_visible(False)
plt.savefig(os.path.join(F,'figure_peptide_blind_baseline.png'), dpi=210, bbox_inches='tight')
print('wrote figure_peptide_blind_baseline.png')
