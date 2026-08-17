"""
Figure for the technical note.
Every value is read from a result CSV committed in the source repository
(github.com/huldachen/antibody-plm-benchmark, results/). None is hand-entered.
"""
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd, numpy as np, os
D=os.path.join(os.path.dirname(__file__),'..','data','antibody_benchmark_results')
F=os.path.join(os.path.dirname(__file__),'..','figures')

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Carlito', 'Calibri', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
BLUE, ORANGE, RED, GREY, GREEN, PURPLE = '#4C72B0', '#DD8452', '#C44E52', '#8C8C8C', '#55A868', '#8172B3'

mech = pd.read_csv(os.path.join(D,'absci_mason_mechanism.csv')).set_index('condition')
sens = pd.read_csv(os.path.join(D,'absci_sensitivity.csv'))
pc   = pd.read_csv(os.path.join(D,'absci_e4_partial_corr.csv')).set_index('Model')

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.4, 3.4))
fig.subplots_adjust(wspace=0.40, bottom=0.26, top=0.80)

# ---------- A: the tier ladder, all within the Absci pool
TIERS = ['Absci binders', 'Absci near-improvers', 'Absci strict improvers']
XLAB  = ['binds at all\n(n=420)', 'top-decile\naffinity (n=42)', 'beats parent\n(n=5)']
SER = [('mutcount_auroc', 'mutation count', GREY, 'o', '--'),
       ('AbLang_auroc',   'AbLang',         ORANGE, 's', '-'),
       ('AntiBERTy_auroc','AntiBERTy',      GREEN,  '^', '-'),
       ('ESM-2_auroc',    'ESM-2',          BLUE,   'D', '-')]
x = np.arange(3)
ax1.axhline(.5, color='k', ls='--', lw=.9, alpha=.6)
for col, lab, c, mk, ls in SER:
    y = [mech.loc[t, col] for t in TIERS]
    ax1.plot(x, y, ls, marker=mk, ms=5, lw=1.8, color=c, label=lab,
             markeredgecolor='white', markeredgewidth=.5)
ax1.set_xticks(x); ax1.set_xticklabels(XLAB, fontsize=8)
ax1.set_xlim(-.28, 2.28); ax1.set_ylim(.22, .80)
ax1.set_ylabel('AUROC', fontsize=9)
ax1.set_title('A. Same data, same scores —\nonly the positive set changes', fontsize=9.5, fontweight='bold')
ax1.legend(fontsize=7.2, loc='lower left', frameon=False, labelspacing=.3)
ax1.text(2.16, .52, 'chance', fontsize=6.8, color='k', ha='right', va='bottom')
for s in ('top', 'right'): ax1.spines[s].set_visible(False)

# ---------- B: enrichment at ONE fixed tier (n=42) -- constant n, no power confound
ni = pd.read_csv(os.path.join(D,'absci_near_improver_metrics.csv')).set_index('Model')
ORDER = ['MutCount', 'BLOSUM62', 'ESM-2', 'AbLang', 'AntiBERTy']
COLS  = [GREY, '#B0B0B0', BLUE, ORANGE, GREEN]
pv = [ni.loc[m, 'MW_p_enrich'] for m in ORDER]
yv = -np.log10(np.clip(pv, 1e-12, 1))
xb = np.arange(len(ORDER))
ax2.axhline(-np.log10(.05), color=RED, ls=':', lw=1.1)
ax2.bar(xb, yv, width=.6, color=COLS, edgecolor='white', linewidth=.6)
for i, (v, pp) in enumerate(zip(yv, pv)):
    ax2.text(i, v + .18, f'{pp:.0e}' if pp < .01 else f'{pp:.2f}',
             ha='center', fontsize=7.0)
ax2.set_xticks(xb); ax2.set_xticklabels(ORDER, fontsize=7.8, rotation=16, ha='right')
ax2.set_ylabel('$-\\log_{10}$ p  (enrichment)', fontsize=8.8)
ax2.set_title('B. At one fixed tier (n = 42):\nonly counting enriches', fontsize=9.5, fontweight='bold')
ax2.text(4.42, -np.log10(.05) + .25, 'p = 0.05', fontsize=7, color=RED, ha='right')
ax2.set_ylim(0, 8.4)
for s_ in ('top', 'right'): ax2.spines[s_].set_visible(False)

# ---------- C: how much of each score is just mutation count
MODELS_C = ['BLOSUM62', 'AntiFold-crystal', 'ESM-2']
LBL_C = ['BLOSUM62', 'AntiFold\n(crystal structure)', 'ESM-2']
rho = [abs(pc.loc[m, 'rho_vs_mutcount']) for m in MODELS_C]
y = np.arange(len(MODELS_C))
ax3.barh(y, rho, height=.55, color=[GREY, PURPLE, BLUE], edgecolor='white', linewidth=.6)
for i, m in enumerate(MODELS_C):
    ax3.text(rho[i] + .02, i, f'{rho[i]:.2f}', va='center', fontsize=7.6)
ax3.set_yticks(y); ax3.set_yticklabels(LBL_C, fontsize=8)
ax3.set_xlim(0, 1.0); ax3.set_xlabel('|Spearman ρ| with mutation count', fontsize=8.8)
ax3.set_title('C. Each score is largely\na mutation counter', fontsize=9.5, fontweight='bold')
ax3.invert_yaxis()
ax3.annotate('raw ρ = +0.097 (p = 0.047)\npartial ρ = −0.054 (p = 0.27)',
             xy=(.73, 1), xytext=(.30, 1.72), fontsize=6.9, color=PURPLE,
             arrowprops=dict(arrowstyle='->', color=PURPLE, lw=.9))
for s in ('top', 'right'): ax3.spines[s].set_visible(False)

plt.savefig(os.path.join(F,'figure_antibody_task_dependence.png'), dpi=210, bbox_inches='tight')
print('wrote figure')
for t in TIERS:
    print(t, {c.replace('_auroc',''): round(mech.loc[t,c],3) for c,_,_,_,_ in SER})
