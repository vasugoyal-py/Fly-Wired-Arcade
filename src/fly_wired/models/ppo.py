"""Small custom PPO trainer shared by every policy architecture."""
from dataclasses import dataclass

import numpy as np
import torch
from torch.distributions import Categorical


@dataclass
class PPOConfig:
    lr: float=3e-4; gamma: float=0.99; gae_lambda: float=0.95; clip: float=0.2
    value_coef: float=0.5; entropy_coef: float=0.02; epochs: int=4; minibatch: int=128; grad_clip: float=0.5

def act(model, obs, deterministic=False):
    with torch.no_grad():
        logits,value,_=model(torch.as_tensor(obs,dtype=torch.float32))
        dist=Categorical(logits=logits); action=logits.argmax(-1) if deterministic else dist.sample()
        return int(action.item()),float(value.item()),float(dist.log_prob(action).item())

def update(model, optimizer, batch, config):
    obs,actions,old_logp,returns,advantages=[x for x in batch]
    advantages=(advantages-advantages.mean())/(advantages.std(unbiased=False)+1e-8)
    n=len(actions); metrics=[]
    for _ in range(config.epochs):
        order=torch.randperm(n)
        for start in range(0,n,config.minibatch):
            ix=order[start:start+config.minibatch]; logits,v,_=model(obs[ix]); dist=Categorical(logits=logits)
            ratio=torch.exp(dist.log_prob(actions[ix])-old_logp[ix])
            policy=-torch.minimum(ratio*advantages[ix],torch.clamp(ratio,1-config.clip,1+config.clip)*advantages[ix]).mean()
            value=((v-returns[ix])**2).mean(); entropy=dist.entropy().mean()
            loss=policy+config.value_coef*value-config.entropy_coef*entropy
            optimizer.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),config.grad_clip); optimizer.step()
            metrics.append((float(policy.detach()),float(value.detach()),float(entropy.detach())))
    return np.mean(metrics,axis=0).tolist()

def collect(model,env,steps,seed,config,device='cpu'):
    obs,_=env.reset(seed=seed); rows=[]; episode_returns=[]; ep=0
    for _ in range(steps):
        action,value,logp=act(model,obs); nxt,reward,term,trunc,_info=env.step(action)
        rows.append((obs.copy(),action,logp,reward,value,term or trunc)); ep+=reward; obs=nxt
        if term or trunc:
            episode_returns.append(ep); obs,_=env.reset(); ep=0
    with torch.no_grad(): next_value=float(model(torch.as_tensor(obs,dtype=torch.float32))[1].item())
    adv=np.zeros(len(rows),dtype=np.float32); gae=0.0
    for i in range(len(rows)-1,-1,-1):
        _,_,_,r,v,done=rows[i]; nv=next_value if i==len(rows)-1 else rows[i+1][4]
        delta=r+config.gamma*nv*(not done)-v; gae=delta+config.gamma*config.gae_lambda*(not done)*gae; adv[i]=gae
    returns=adv+np.array([x[4] for x in rows],dtype=np.float32)
    tensors=(torch.tensor(np.stack([x[0] for x in rows]),dtype=torch.float32),torch.tensor([x[1] for x in rows]),torch.tensor([x[2] for x in rows]),torch.tensor(returns),torch.tensor(adv))
    return tensors,episode_returns
