"""Matched chunked PPO benchmark with shared fixed evaluation seeds."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from fly_wired.connectome.baselines import (
 DenseMLPPolicy,
 RandomSparsePolicy,
 active_trainable_params,
 parameter_audit,
)
from fly_wired.connectome.circuit import load_circuit
from fly_wired.envs.fly_swatter_env import FlySwatterEnv
from fly_wired.models.bio_net import FlyWiredPolicy
from fly_wired.models.ppo import PPOConfig, act, collect, update

EVAL_SEEDS=list(range(7000,7030))
def evaluate(model,seeds,speed,count):
 rows=[]; acts=np.zeros(4)
 for seed in seeds:
  env=FlySwatterEnv(swatter_speed=speed,swatter_count=count); obs,_=env.reset(seed=seed); ret=0
  while True:
   a,_,_=act(model,obs,True); acts[a]+=1; obs,r,t,tr,info=env.step(a); ret+=r
   if t or tr:break
  rows.append((ret,info['dodges'],info['survival_steps'],info['squashed'],info['encounters']))
 return {'return':float(np.mean([x[0] for x in rows])),'dodge_rate':float(sum(x[1] for x in rows)/max(1,sum(x[4] for x in rows))),'episode_dodge_rate':float(np.mean([x[1]>0 for x in rows])),'survival':float(np.mean([x[2] for x in rows])),'squash_rate':float(np.mean([x[3] for x in rows])),'mean_encounters':float(np.mean([x[4] for x in rows])),'action_pct':(acts/acts.sum()).tolist()}
def main():
 p=argparse.ArgumentParser(); p.add_argument('--steps',type=int,default=100000); p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33]); p.add_argument('--rollout',type=int,default=2048); p.add_argument('--eval-every',type=int,default=25000); a=p.parse_args()
 torch.set_num_threads(1); root=Path(__file__).resolve().parents[1]; c=load_circuit(root/'data/processed'); cfg=PPOConfig(); out=root/'results'; out.mkdir(exist_ok=True); curves=[]; audits=[]; final=[]
 for seed in a.seeds:
  for name in ('fly_wired','random_sparse','dense'):
   torch.manual_seed(seed); np.random.seed(seed); bio=FlyWiredPolicy(c,dale=(name=='fly_wired'))
   model=bio if name=='fly_wired' else RandomSparsePolicy(c,seed=seed) if name=='random_sparse' else DenseMLPPolicy(active_trainable_params(bio))
   audits += [{**x,'seed':seed} for x in parameter_audit({name:model})]; opt=torch.optim.Adam(model.parameters(),lr=cfg.lr); env=FlySwatterEnv(); done=0; next_eval=a.eval_every; best=-float('inf')
   while done<a.steps:
    take=min(a.rollout,a.steps-done); batch,_=collect(model,env,take,seed+done,cfg); update(model,opt,batch,cfg); done+=take
    if done>=next_eval or done==a.steps:
     ev=evaluate(model,EVAL_SEEDS,.018,1); row={'seed':seed,'model':name,'steps':done,**{k:v for k,v in ev.items() if k!='action_pct'}}; curves.append(row)
     if ev['return']>best:best=ev['return']; torch.save(model.state_dict(),out/f'{name}_seed{seed}_best.pt')
     while next_eval<=done:next_eval+=a.eval_every
     print(row,flush=True)
   torch.save(model.state_dict(),out/f'{name}_seed{seed}_final.pt'); final_ev=evaluate(model,EVAL_SEEDS,.018,1); final.append({'seed':seed,'model':name,**final_ev})
   env.close(); del model,opt
 def save_csv(path,rows):
  with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 save_csv(out/'learning_curve_metrics.csv',curves); save_csv(out/'benchmark_metrics.csv',final);save_csv(out/'parameter_audit.csv',audits)
 (out/'benchmark_run.json').write_text(json.dumps({'steps_per_arm_seed':a.steps,'seeds':a.seeds,'eval_seeds':EVAL_SEEDS,'ppo':cfg.__dict__},indent=2))
if __name__=='__main__':main()
