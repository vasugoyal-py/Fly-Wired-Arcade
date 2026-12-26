"""OOD and paired eye-ablation evaluation for every final checkpoint."""
import csv
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from fly_wired.connectome.baselines import (
 DenseMLPPolicy,
 RandomSparsePolicy,
 active_trainable_params,
)
from fly_wired.connectome.circuit import load_circuit
from fly_wired.envs.fly_swatter_env import FlySwatterEnv
from fly_wired.models.bio_net import FlyWiredPolicy
from fly_wired.models.ppo import act

root=Path(__file__).resolve().parents[1]; c=load_circuit(root/'data/processed'); seeds=[11,22,33]; eval_seeds=list(range(7000,7030)); rows=[]; eye=[]
for seed in seeds:
 for name in ('fly_wired','random_sparse','dense'):
  base=FlyWiredPolicy(c,dale=(name=='fly_wired')) if name=='fly_wired' else RandomSparsePolicy(c,seed=seed) if name=='random_sparse' else DenseMLPPolicy(active_trainable_params(FlyWiredPolicy(c,dale=True)))
  base.load_state_dict(torch.load(root/'results'/f'{name}_seed{seed}_final.pt',weights_only=True))
  for scenario,speed,count in (('normal',.018,1),('fast',.03,1),('multi',.018,2)):
   stats=[]; actions=np.zeros(4)
   for es in eval_seeds:
    env=FlySwatterEnv(swatter_speed=speed,swatter_count=count); obs,_=env.reset(seed=es); total=0
    while True:
     a,_,_=act(base,obs,True); actions[a]+=1; obs,r,t,tr,info=env.step(a); total+=r
     if t or tr:break
    stats.append((total,info['dodges'],info['encounters'],info['squashed'],info['survival_steps']))
   rows.append({'seed':seed,'model':name,'scenario':scenario,'return':np.mean([x[0] for x in stats]),'dodge_rate':sum(x[1] for x in stats)/max(1,sum(x[2] for x in stats)),'episode_dodge_rate':np.mean([x[1]>0 for x in stats]),'encounters':np.mean([x[2] for x in stats]),'squash_rate':np.mean([x[3] for x in stats]),'survival':np.mean([x[4] for x in stats]),'action_pct':(actions/actions.sum()).tolist()})
  # Paired normal/blindfold runs use exactly the same seed list and checkpoint.
  for blind in (False,True):
   stats=[]; actions=np.zeros(4)
   for es in eval_seeds:
    env=FlySwatterEnv(swatter_speed=.018,swatter_count=1); obs,_=env.reset(seed=es); total=0
    while True:
     model_obs=obs.copy()
     if blind:model_obs[:4]=0
     a,_,_=act(base,model_obs,True); actions[a]+=1; obs,r,t,tr,info=env.step(a); total+=r
     if t or tr:break
    stats.append((total,info['dodges'],info['encounters'],info['squashed'],info['survival_steps']))
   eye.append({'seed':seed,'model':name,'condition':'blindfolded' if blind else 'normal','return':np.mean([x[0] for x in stats]),'dodge_rate':sum(x[1] for x in stats)/max(1,sum(x[2] for x in stats)),'squash_rate':np.mean([x[3] for x in stats]),'survival':np.mean([x[4] for x in stats]),'action_pct':(actions/actions.sum()).tolist()})
def save(file,data):
 with (root/'results'/file).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
save('ood_metrics.csv',rows); save('eye_ablation_metrics.csv',eye); print('OOD rows',len(rows),'eye rows',len(eye))
