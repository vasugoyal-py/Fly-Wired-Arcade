"""Render learning curves and OOD dodge-rate plots from benchmark CSV files."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]; out=root/'results'
curves=pd.read_csv(out/'learning_curve_metrics.csv'); ood=pd.read_csv(out/'ood_metrics.csv')
fig,axs=plt.subplots(1,2,figsize=(12,4.5))
for model,g in curves.groupby('model'):
 s=g.groupby('steps').dodge_rate.agg(['mean','std']).reset_index(); axs[0].plot(s.steps,s['mean'],marker='o',label=model); axs[0].fill_between(s.steps,(s['mean']-s['std']).clip(0,1),(s['mean']+s['std']).clip(0,1),alpha=.15)
axs[0].set(xlabel='Environment steps',ylabel='Dodge rate',title='Final evaluation after 300k training steps'); axs[0].legend()
order=['normal','fast','multi']; models=['fly_wired','random_sparse','dense']; x=range(len(order)); width=.24
for i,m in enumerate(models):
 vals=[ood[(ood.model==m)&(ood.scenario==s)].dodge_rate.mean() for s in order]; axs[1].bar([z+(i-1)*width for z in x],vals,width,label=m)
axs[1].set_xticks(list(x),order); axs[1].set(ylim=(0,1),ylabel='Dodge rate',title='OOD generalization'); axs[1].legend()
fig.tight_layout(); fig.savefig(out/'benchmark_plots.png',dpi=180); plt.close(fig)
# Separate OOD figure for README and review.
fig,ax=plt.subplots(figsize=(7,4.5))
for i,m in enumerate(models):
 vals=[ood[(ood.model==m)&(ood.scenario==sc)].dodge_rate.mean() for sc in order]; ax.bar([z+(i-1)*width for z in x],vals,width,label=m)
ax.set_xticks(list(x),order); ax.set(ylim=(0,1),ylabel='Dodge rate',title='OOD dodge rate'); ax.legend(); fig.tight_layout(); fig.savefig(out/'ood_generalization.png',dpi=180); plt.close(fig)
