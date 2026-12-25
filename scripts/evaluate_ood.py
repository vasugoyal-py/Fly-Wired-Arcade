"""Evaluate saved checkpoints on normal, fast, and multi-swatter conditions."""
from pathlib import Path
import sys,csv,numpy as np,torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from fly_wired.connectome.circuit import load_circuit
from fly_wired.models.bio_net import FlyWiredPolicy
from fly_wired.connectome.baselines import RandomSparsePolicy,DenseMLPPolicy,active_trainable_params
from fly_wired.envs.fly_swatter_env import FlySwatterEnv
from fly_wired.models.ppo import act
root=Path(__file__).resolve().parents[1]; c=load_circuit(root/'data/processed'); rows=[]
for name in ('fly_wired','random_sparse','dense'):
 for scenario,speed,count,blind in (('normal',.018,1,False),('fast',.03,1,False),('multi',.018,2,False),('normal_blind',.018,1,True)):
  model=FlyWiredPolicy(c,dale=(name=='fly_wired')) if name=='fly_wired' else RandomSparsePolicy(c,seed=11) if name=='random_sparse' else DenseMLPPolicy(active_trainable_params(FlyWiredPolicy(c,dale=True)))
  model.load_state_dict(torch.load(root/'results'/f'{name}_seed11.pt',weights_only=True)); stats=[]; acts=np.zeros(4)
  for i in range(30):
   env=FlySwatterEnv(swatter_speed=speed,swatter_count=count); obs,_=env.reset(seed=7000+i); total=0
   while 1:
    if blind: obs=obs.copy(); obs[:4]=0
    a,_,_=act(model,obs,True); acts[a]+=1; obs,r,t,tr,info=env.step(a); total+=r
    if t or tr:break
   stats.append((total,info['dodges'],info['encounters'],info['squashed'],info['survival_steps']))
  rows.append({'model':name,'scenario':scenario,'blindfolded':blind,'return':np.mean([x[0] for x in stats]),'dodge_rate':sum(x[1] for x in stats)/max(1,sum(x[2] for x in stats)),'episode_dodge_rate':np.mean([x[1]>0 for x in stats]),'encounters':np.mean([x[2] for x in stats]),'squash_rate':np.mean([x[3] for x in stats]),'survival':np.mean([x[4] for x in stats]),'action_pct':(acts/acts.sum()).tolist()})
with (root/'results'/'ood_metrics.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
print(*rows,sep='\n')

