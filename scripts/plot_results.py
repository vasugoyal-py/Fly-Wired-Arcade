"""Publication-style aggregate benchmark plots."""
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parents[1]; out=root/'results'; out.mkdir(exist_ok=True)
curves=pd.read_csv(out/'learning_curve_metrics.csv'); ood=pd.read_csv(out/'ood_metrics.csv'); eye=pd.read_csv(out/'eye_ablation_metrics.csv'); base=pd.read_csv(out/'baseline_metrics.csv')
models=['fly_wired','random_sparse','dense']; labels=['Fly-Wired','Random-Sparse','Dense MLP']; colors=['#2878B5','#E07A24','#4A9B68']
fig,axs=plt.subplots(1,3,figsize=(15,4.8))
for metric,ax,title in zip(['return','dodge_rate','survival'],axs,['Episode return','Event dodge rate','Survival steps']):
 for m,label,col in zip(models,labels,colors):
  g=curves[curves.model==m].groupby('steps')[metric].agg(['mean','std']).reset_index(); ax.plot(g.steps,g['mean'],marker='o',label=label,color=col); sd=g['std'].fillna(0); ax.fill_between(g.steps,g['mean']-sd,g['mean']+sd,color=col,alpha=.17)
 ax.set_xlabel('Training steps'); ax.set_ylabel(title); ax.grid(alpha=.2)
axs[0].legend(frameon=False); fig.tight_layout(); fig.savefig(out/'learning_curves.png',dpi=240); plt.close(fig)
# OOD grouped charts, with baseline Normal event-rate reference lines.
fig,axs=plt.subplots(1,2,figsize=(11,4.7)); scenarios=['normal','fast','multi']; x=np.arange(3); width=.23
for ax,metric,title in zip(axs,['dodge_rate','survival'],['Event dodge rate','Survival steps']):
 for i,(m,label,col) in enumerate(zip(models,labels,colors)):
  g=ood[ood.model==m].groupby('scenario')[metric].agg(['mean','std']).reindex(scenarios); ax.bar(x+(i-1)*width,g['mean'],width,label=label,color=col,yerr=g['std'].fillna(0),capsize=3)
 if metric=='dodge_rate':
  ref=base[base.scenario=='normal'].groupby('model').dodge_rate.mean(); ax.axhline(ref['heuristic'],color='#222',ls='--',label='Looming heuristic (Normal)')
 ax.set_xticks(x,['Normal','Fast','Multi']); ax.set_ylabel(title); ax.grid(axis='y',alpha=.2)
axs[0].legend(frameon=False,fontsize=8); fig.tight_layout(); fig.savefig(out/'ood_generalization.png',dpi=240); plt.close(fig)
# Paired eye ablation aggregated per training seed.
fig,axs=plt.subplots(1,3,figsize=(12,4.4))
for ax,metric,title in zip(axs,['dodge_rate','survival','return'],['Event dodge rate','Survival steps','Episode return']):
 for i,(m,label,col) in enumerate(zip(models,labels,colors)):
  g=eye[eye.model==m].groupby('condition')[metric].agg(['mean','std']).reindex(['normal','blindfolded']); positions=[i-.18,i+.18]; ax.bar(positions[0],g.loc['normal','mean'],.34,color=col,alpha=.95); ax.bar(positions[1],g.loc['blindfolded','mean'],.34,color=col,alpha=.4); ax.errorbar(positions,g['mean'],yerr=g['std'].fillna(0),fmt='none',ecolor='black',capsize=2)
 ax.set_xticks(range(3),labels); ax.set_title(title); ax.grid(axis='y',alpha=.2)
axs[0].legend(handles=[plt.Rectangle((0,0),1,1,color='#777',alpha=.95,label='Normal'),plt.Rectangle((0,0),1,1,color='#777',alpha=.45,label='Blindfolded')],frameon=False); fig.tight_layout(); fig.savefig(out/'eye_ablation.png',dpi=240); plt.close(fig)
# Layered actual circuit graph; colors encode presynaptic transmitter class.
ne=pd.read_csv(root/'data/processed/neurons.csv'); ed=pd.read_csv(root/'data/processed/edges.csv'); G=nx.DiGraph(); ids={int(r.root_id):r for r in ne.itertuples()}
for r in ne.itertuples(): G.add_node(int(r.root_id),role=r.role,cell_type=r.cell_type)
for r in ed.itertuples(): G.add_edge(int(r.pre_pt_root_id),int(r.post_pt_root_id),nt=r.nt_type)
roles={'sensory':0,'interneuron':1,'descending':2}; pos={}
for role,x0 in roles.items():
 nodes=[n for n,d in G.nodes(data=True) if d['role']==role]; nodes.sort(key=lambda n:(str(G.nodes[n]['cell_type']),n))
 for j,n in enumerate(nodes): pos[n]=(x0,j/max(1,len(nodes)-1))
fig,ax=plt.subplots(figsize=(11,7)); ach=[(u,v) for u,v,d in G.edges(data=True) if d['nt']=='ACH']; inh=[(u,v) for u,v,d in G.edges(data=True) if d['nt']=='INHIBITORY']; nx.draw_networkx_edges(G,pos,edgelist=ach,edge_color='#D28B26',alpha=.12,width=.45,arrows=False,ax=ax); nx.draw_networkx_edges(G,pos,edgelist=inh,edge_color='#5877B8',alpha=.28,width=.7,arrows=False,ax=ax)
for role,col in [('sensory','#2878B5'),('interneuron','#B7B7B7'),('descending','#C63E46')]: nx.draw_networkx_nodes(G,pos,nodelist=[n for n,d in G.nodes(data=True) if d['role']==role],node_size=13,node_color=col,label=role,ax=ax)
ax.set_xlim(-.2,2.2); ax.set_xticks([0,1,2],['LC4 / LPLC2','Interneurons','Descending neurons']); ax.set_yticks([]); ax.legend(frameon=False,loc='upper right'); ax.set_title(f'FlyWire FAFB v783 circuit: {G.number_of_nodes()} neurons, {G.number_of_edges()} summed pairs (ACH orange, inhibitory blue)'); fig.tight_layout(); fig.savefig(out/'connectome_circuit.png',dpi=240); plt.close(fig)
