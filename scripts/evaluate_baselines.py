"""Evaluate fixed-seed zero-learning baselines on the benchmark seed set."""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from fly_wired.envs.fly_swatter_env import FlySwatterEnv

root=Path(__file__).resolve().parents[1]; seeds=list(range(7000,7030)); scenarios={'normal':(.018,1,.065),'fast':(.03,1,.10),'multi':(.018,2,.08)}
def heuristic(o,ready):
 size=max(o[0],o[1]); rate=max(o[2],o[3]); threat=size>.10 or rate>.012
 if threat and ready:return 3
 if o[0]+o[2]>o[1]+o[3]:return 2
 if o[1]+o[3]>o[0]+o[2]:return 1
 return 0
rows=[]
for sc,(speed,count,radius) in scenarios.items():
 for pol in ('random','cruise','left','right','heuristic'):
  records=[]
  for seed in seeds:
   env=FlySwatterEnv(swatter_speed=speed,swatter_count=count,strike_radius=radius); obs,_=env.reset(seed=seed); env.action_space.seed(seed); total=0
   while True:
    a=int(env.action_space.sample()) if pol=='random' else 0 if pol=='cruise' else 1 if pol=='left' else 2 if pol=='right' else heuristic(obs,env.cooldown==0)
    obs,r,t,tr,info=env.step(a); total+=r
    if t or tr:break
   records.append((total,info['dodges'],info['encounters'],info['squashed'],info['survival_steps']))
  row={'model':pol,'scenario':sc,'return':np.mean([x[0] for x in records]),'dodge_rate':sum(x[1] for x in records)/max(1,sum(x[2] for x in records)),'squash_rate':np.mean([x[3] for x in records]),'survival':np.mean([x[4] for x in records]),'encounters':np.mean([x[2] for x in records])}; rows.append(row); print(row)
with (root/'results'/'baseline_metrics.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
