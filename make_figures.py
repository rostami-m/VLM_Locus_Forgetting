"""Generate the three paper figures as vector PDFs from /tmp/figdata.json.
Design: form-by-job. Fig1 = sequential-hue heatmap (magnitude across 6 families).
Fig2 = grouped bars, CVD-safe categorical, data-free vs data-storing distinguished.
Fig3 = intra-LLM band bars showing the DIR-early/RDT-late dissociation.
Thin marks, recessive axes, direct value labels, bootstrap 95% CIs where shown."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

plt.rcParams.update({
    "font.size": 9, "font.family": "sans-serif", "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#888888", "axes.linewidth": 0.6,
    "xtick.color": "#444444", "ytick.color": "#444444", "figure.dpi": 200,
})
D = json.load(open("/tmp/figdata.json"))
OUT = "paper/figures/"

# ---- Fig 1: locus heatmap (6 families x [DIR/RDT x vision/proj/llm]) ----
fams = ['Qwen2-VL-2B','LLaVA-1.5-7B','Qwen2.5-VL-7B','SmolVLM-2B','Idefics2-8B','LLaVA-Next-7B']
cols = [('DIR','vision'),('DIR','projector'),('DIR','llm'),('RDT','vision'),('RDT','projector'),('RDT','llm')]
collabels = ['Vis','Proj','LLM','Vis','Proj','LLM']
M = np.array([[ (D['heat'][f].get(f"{p}_{pl}") or {}).get('mean') or 0.0 for p,pl in cols] for f in fams])
# sequential single-hue (white -> deep blue): magnitude of forgetting, inherently CVD-safe
cmap = LinearSegmentedColormap.from_list("forget", ["#f7fbff","#c6dbef","#6baed6","#2171b5","#08306b"])
fig, ax = plt.subplots(figsize=(6.4, 3.1))
im = ax.imshow(M, cmap=cmap, vmin=0, vmax=0.9, aspect="auto")
ax.set_xticks(range(6)); ax.set_xticklabels(collabels)
ax.set_yticks(range(len(fams))); ax.set_yticklabels(fams)
# group headers DIR / RDT
ax.text(1, -0.9, "DIR conflict", ha="center", fontsize=9, fontweight="bold")
ax.text(4, -0.9, "RDT conflict", ha="center", fontsize=9, fontweight="bold")
ax.axvline(2.5, color="white", lw=3)  # separate DIR|RDT blocks
for i in range(len(fams)):
    for j in range(6):
        v = M[i, j]
        ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=7.5,
                color="white" if v > 0.45 else "#222222")
ax.set_xticks(np.arange(-.5,6,1), minor=True); ax.set_yticks(np.arange(-.5,len(fams),1), minor=True)
ax.grid(which="minor", color="white", lw=1.5); ax.tick_params(which="minor", length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.set_label("Forgetting (acc. drop)", fontsize=8)
cb.outline.set_visible(False)
ax.set_title("Forgetting concentrates at the LLM in every family", fontsize=10, pad=18)
fig.tight_layout(); fig.savefig(OUT+"fig1_locus_heatmap.pdf", bbox_inches="tight"); plt.close(fig)

# ---- Fig 2: method comparison (grouped bars, forgetting down + accuracy) ----
order = ['naive','l2sp','pcgrad','ewc','replay','placement','placement_replay','placement_ewc']
labels = ['Naive','L2-SP','PCGrad','EWC','Replay$^\\dagger$','Place','Place\n+Rep$^\\dagger$','Place\n+EWC']
mth = D['methods']
fg = [mth[m]['forget'] for m in order]
fg_lo = [mth[m]['forget']-mth[m]['forget_ci'][0] for m in order]
fg_hi = [mth[m]['forget_ci'][1]-mth[m]['forget'] for m in order]
acc = [mth[m]['acc'] for m in order]
# color by identity: ours = teal, baselines = gray, data-storing get a hatch
OURS="#1b7f79"; BASE="#9aa0a6"
colors=[OURS if 'placement' in m else BASE for m in order]
hatch=['//' if m in ('replay','placement_replay') else '' for m in order]
fig, (a1,a2) = plt.subplots(1,2, figsize=(7.4,3.3))
x=np.arange(len(order))
b=a1.bar(x, fg, yerr=[fg_lo,fg_hi], color=colors, width=0.7, capsize=2,
         error_kw={'lw':0.8,'ecolor':'#555'})
for bar,h in zip(b,hatch): bar.set_hatch(h)
# place value labels ABOVE the upper CI whisker cap (not the bar top) to avoid overlap
for xi,v,hi in zip(x,fg,fg_hi): a1.text(xi, v+hi+0.035, f"{v:.2f}", ha="center", fontsize=7, color="#333")
a1.set_xticks(x); a1.set_xticklabels(labels, fontsize=6.8); a1.set_ylabel("Avg. forgetting  (lower better)")
a1.set_ylim(0,1.02); a1.set_title("Forgetting on a 4-skill stream", fontsize=9)
b2=a2.bar(x, acc, color=colors, width=0.7)
for bar,h in zip(b2,hatch): bar.set_hatch(h)
for xi,v in zip(x,acc): a2.text(xi, v+0.015, f"{v:.2f}", ha="center", fontsize=7)
a2.set_xticks(x); a2.set_xticklabels(labels, fontsize=6.8); a2.set_ylabel("Avg. accuracy  (higher better)")
a2.set_ylim(0,1.12); a2.set_title("Final accuracy", fontsize=9)
fig.suptitle("Conflict-aware placement: data-free, beats the CL toolbox standalone, composes with replay", fontsize=10)
# legend above the panels, out of the bars
from matplotlib.patches import Patch
fig.legend(handles=[Patch(facecolor=OURS,label='placement (ours)'),
                    Patch(facecolor=BASE,label='CL baseline'),
                    Patch(facecolor='white',edgecolor='#555',hatch='//',label='$\\dagger$ stores data')],
           fontsize=7, loc='upper center', bbox_to_anchor=(0.5,0.93), ncol=3, frameon=False)
fig.tight_layout(rect=[0,0,1,0.88]); fig.savefig(OUT+"fig2_method_bars.pdf", bbox_inches="tight"); plt.close(fig)

# ---- Fig 3: intra-LLM depth dissociation (bands), 3 families ----
labs=['Qwen2-VL-2B','Qwen2.5-VL-7B','LLaVA-1.5-7B']
fig,axes=plt.subplots(1,3, figsize=(7.6,2.7), sharey=True)
DIRc="#d1495b"; RDTc="#2e6f95"  # two-hue categorical, CVD-checked separation
for ax,lab in zip(axes,labs):
    b=D['bands'][lab]; x=np.arange(3); w=0.38
    dv=[(b.get(f"DIR_{k}") or {}).get('mean') or 0 for k in ['early','mid','late']]
    rv=[(b.get(f"RDT_{k}") or {}).get('mean') or 0 for k in ['early','mid','late']]
    ax.bar(x-w/2, dv, w, color=DIRc, label='DIR')
    ax.bar(x+w/2, rv, w, color=RDTc, label='RDT')
    for xi,v in zip(x-w/2,dv): ax.text(xi,v+0.015 if v>=0 else v-0.05,f"{v:.2f}",ha="center",fontsize=6,color=DIRc)
    for xi,v in zip(x+w/2,rv): ax.text(xi,v+0.015 if v>=0 else v-0.05,f"{v:.2f}",ha="center",fontsize=6,color=RDTc)
    ax.set_xticks(x); ax.set_xticklabels(['Early','Mid','Late'], fontsize=8); ax.set_title(lab, fontsize=8.5)
    ax.axhline(0,color="#888",lw=0.5)
axes[0].set_ylabel("Forgetting"); axes[0].legend(fontsize=8, frameon=False, loc='upper right')
fig.suptitle("Within the LLM: the DIR peak is never later than the RDT peak (relative dissociation)", fontsize=9.5)
fig.tight_layout(rect=[0,0,1,0.93]); fig.savefig(OUT+"fig3_intrallm_bands.pdf", bbox_inches="tight"); plt.close(fig)
print("wrote fig1_locus_heatmap.pdf, fig2_method_bars.pdf, fig3_intrallm_bands.pdf")
