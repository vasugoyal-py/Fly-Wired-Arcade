"""Twenty-episode zero-learning and looming-heuristic calibration."""
import sys,numpy as np
sys.path.insert(0,'src')
from fly_wired.envs.fly_swatter_env import FlySwatterEnv
SCENARIOS={'normal':(.018,1,.065),'fast':(.03,1,.10),'multi':(.018,2,.08)}
def heuristic(o,ready):
 size=max(o[0],o[1]); rate=max(o[2],o[3]); threat=size>.10 or rate>.012
 if threat and ready:return 3
 if o[0]+o[2]>o[1]+o[3]:return 2
 if o[1]+o[3]>o[0]+o[2]:return 1
 return 0
for sc,(speed,count,radius) in SCENARIOS.items():
 for pol in ('random','cruise','left','right','heuristic'):
  records=[]
  for seed in range(50):
   env=FlySwatterEnv(swatter_speed=speed,swatter_count=count,strike_radius=radius); obs,_=env.reset(seed=seed); total=0
   while True:
    a=int(env.action_space.sample()) if pol=='random' else 0 if pol=='cruise' else 1 if pol=='left' else 2 if pol=='right' else heuristic(obs,env.cooldown==0)
    obs,r,t,tr,info=env.step(a); total+=r
    if t or tr:break
   records.append((info['encounters'],info['dodges'],info['squashed'],info['survival_steps'],total,info['jumps']))
  m=np.mean(records,axis=0); print(sc,pol,{'encounters':m[0],'dodges':m[1],'dodge_rate':m[1]/max(1,m[0]),'squash_rate':m[2],'survival':m[3],'return':m[4],'jumps':m[5]})



