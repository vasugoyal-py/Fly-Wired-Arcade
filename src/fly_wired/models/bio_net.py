"""Edge-parameterized sparse recurrent FlyWire policy."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

class FlyWiredPolicy(nn.Module):
    def __init__(self,circuit,obs_dim=8,action_dim=4,ticks=4,dale=False):
        super().__init__(); self.ticks=ticks; self.dale=dale; n=circuit.n_neurons
        mask=torch.as_tensor(circuit.adjacency,dtype=torch.float32); signs=torch.as_tensor(circuit.signs,dtype=torch.float32); counts=torch.as_tensor(circuit.synapse_counts,dtype=torch.float32)
        target,source=torch.nonzero(mask,as_tuple=True); self.register_buffer('adj_mask',mask); self.register_buffer('edge_target',target); self.register_buffer('edge_source',source)
        self.register_buffer('sign_mask',signs); self.register_buffer('edge_sign',signs[target,source]); self.register_buffer('edge_syn_count',counts[target,source]); self.register_buffer('synapse_counts',counts)
        self.w_raw=nn.Parameter(torch.empty(len(target))); fan_in=torch.bincount(target,minlength=n).clamp_min(1).float()
        # Per-target scaling keeps recurrent input variance bounded across heterogeneous degrees.
        init=(torch.log1p(self.edge_syn_count)/8.0)/torch.sqrt(fan_in[target])
        with torch.no_grad():
            if dale:
                init=init.clamp_min(1e-4); self.w_raw.copy_(torch.log(torch.expm1(init)))
            else:self.w_raw.copy_(init*self.edge_sign)
        input_nodes=np.unique(np.concatenate([circuit.input_groups[k] for k in circuit.input_groups])).astype(int)
        self.register_buffer('input_nodes',torch.as_tensor(input_nodes,dtype=torch.long)); imask=torch.zeros(n,1); imask[input_nodes]=1; self.register_buffer('input_node_mask',imask)
        self.w_in=nn.Linear(obs_dim,n,bias=False); self.bias=nn.Parameter(torch.zeros(n))
        self.register_buffer('motor_indices',torch.as_tensor(np.concatenate(list(circuit.output_groups.values())),dtype=torch.long))
        self.actor=nn.Linear(n,action_dim); self.critic=nn.Linear(n,1)
    def effective_edge_weights(self):
        val=F.softplus(self.w_raw)*self.edge_sign if self.dale else self.w_raw
        return val
    def effective_weights(self):
        w=self.w_raw.new_zeros(self.adj_mask.shape); return w.index_put((self.edge_target,self.edge_source),self.effective_edge_weights())
    def forward(self,obs,state=None):
        if obs.dim()==1:obs=obs.unsqueeze(0)
        h=obs.new_zeros((obs.shape[0],self.adj_mask.shape[0])) if state is None else state
        win=self.w_in(obs)*self.input_node_mask.T; weights=self.effective_edge_weights()
        for _ in range(self.ticks):
            messages=h[:,self.edge_source]*weights
            rec=obs.new_zeros((obs.shape[0],self.adj_mask.shape[0])).index_add(1,self.edge_target,messages)
            h=.75*h+.25*torch.tanh(rec+win+self.bias)
        return self.actor(h),self.critic(h).squeeze(-1),h
