"""Matched sparse and dense policy controls plus parameter accounting."""
import numpy as np
import torch
from torch import nn

from ..models.bio_net import FlyWiredPolicy
from .circuit import Circuit


class RandomSparsePolicy(FlyWiredPolicy):
    def __init__(self,circuit,obs_dim=8,action_dim=4,ticks=4,seed=0,dale=False):
        rng=np.random.default_rng(seed); mask=circuit.adjacency.copy(); n=len(mask)
        for dst in range(n):
            degree=int(mask[dst].sum()); mask[dst]=0
            if degree:mask[dst,rng.choice(n,size=degree,replace=False)]=1
        signs=np.zeros_like(mask); counts=np.zeros_like(mask); signs[mask.astype(bool)]=rng.choice([-1,1],size=int(mask.sum())) if dale else 1.0
        random_circuit=Circuit(circuit.neurons,circuit.edges,mask,counts,signs,circuit.input_groups,circuit.output_groups)
        super().__init__(random_circuit,obs_dim,action_dim,ticks,dale=dale)
        with torch.no_grad():
            fan=torch.bincount(self.edge_target,minlength=n).clamp_min(1).float()
            if dale:self.w_raw.copy_(torch.full_like(self.w_raw,-2.0))
            else:self.w_raw.normal_(0,.5); self.w_raw.div_(torch.sqrt(fan[self.edge_target]))

class DenseMLPPolicy(nn.Module):
    def __init__(self,target_params,obs_dim=8,action_dim=4,width=None):
        super().__init__()
        def count(w):return obs_dim*w+w+w*w+w+w*action_dim+action_dim+w+1
        width=width or min(range(2,max(3,int(np.sqrt(target_params))+30)),key=lambda w:abs(count(w)-target_params))
        self.net=nn.Sequential(nn.Linear(obs_dim,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh()); self.actor=nn.Linear(width,action_dim); self.critic=nn.Linear(width,1); self.width=width
    def forward(self,obs,state=None):
        h=self.net(obs); return self.actor(h),self.critic(h).squeeze(-1),h

def active_trainable_params(model):
    if not hasattr(model,'adj_mask'):return sum(p.numel() for p in model.parameters())
    # Edge vector contains only existing topology edges. Include sensory-only input projection and all active node/readout params.
    return model.w_raw.numel()+model.w_in.weight.numel()*int(model.input_node_mask.sum())/model.adj_mask.shape[0]+model.bias.numel()+model.actor.weight.numel()+model.actor.bias.numel()+model.critic.weight.numel()+model.critic.bias.numel()

def parameter_audit(models):
    rows=[]
    for name,m in models.items():
        raw=sum(p.numel() for p in m.parameters()); active=int(active_trainable_params(m)); edges=int(m.adj_mask.sum()) if hasattr(m,'adj_mask') else 0
        rows.append({'model':name,'raw_tensor_elements':raw,'active_trainable_params':active,'topology_edges':edges,'topology_sparsity':1-edges/m.adj_mask.numel() if hasattr(m,'adj_mask') else 0.0})
    return rows
