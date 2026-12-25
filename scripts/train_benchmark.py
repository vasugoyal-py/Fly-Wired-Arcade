"""Chunked, matched multi-seed PPO benchmark with checkpoints and OOD metrics."""
import argparse,csv,sys,json
from pathlib import Path
import numpy as np, torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from fly_wired.connectome.circuit import load_circuit
from fly_wired.connectome.baselines import RandomSparsePolicy,DenseMLPPolicy,parameter_audit,active_trainable_params
from fly_wired.models.bio_net import FlyWiredPolicy
from fly_wired.models.ppo import PPOConfig,collect,update,act
from fly_wired.envs.fly_swatter_env import FlySwatterEnv

def evaluate(model,seed,episodes,speed,count):
    out=[]
    for j in range(episodes):
        env=FlySwatterEnv(swatter_speed=speed,swatter_count=count); obs,_=env.reset(seed=seed+j); ret=0
        while True:
            a,_,_=act(model,obs,True); obs,r,t,tr,info=env.step(a); ret+=r
            if t or tr: break
        out.append((ret,info['dodges'],info['survival_steps'],info['squashed'],info['encounters']))
    return {'return':float(np.mean([x[0] for x in out])),'dodge_rate':float(sum(x[1] for x in out)/max(1,sum(x[4] for x in out))),'episode_dodge_rate':float(np.mean([x[1]>0 for x in out])),'survival':float(np.mean([x[2] for x in out])),'squash_rate':float(np.mean([x[3] for x in out])),'mean_encounters':float(np.mean([x[4] for x in out]))}

def main():
 p=argparse.ArgumentParser(); p.add_argument('--steps',type=int,default=100000); p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33]); p.add_argument('--eval-episodes',type=int,default=20); p.add_argument('--rollout',type=int,default=2048); p.add_argument('--eval-every',type=int,default=20000); a=p.parse_args()
 torch.set_num_threads(1); root=Path(__file__).resolve().parents[1]; c=load_circuit(root/'data/processed'); cfg=PPOConfig(); out=root/'results'; out.mkdir(exist_ok=True); metrics=[]; curves=[]; audits=[]
 for seed in a.seeds:
  for name in ['fly_wired','random_sparse','dense']:
   torch.manual_seed(seed); np.random.seed(seed); bio=FlyWiredPolicy(c,dale=(name=='fly_wired'))
   model=bio if name=='fly_wired' else RandomSparsePolicy(c,seed=seed) if name=='random_sparse' else DenseMLPPolicy(active_trainable_params(bio))
   audits.extend([{**x,'seed':seed} for x in parameter_audit({name:model})]); opt=torch.optim.Adam(model.parameters(),lr=cfg.lr); env=FlySwatterEnv(); done=0; next_eval_step=a.eval_every; episode_returns=[]
   while done<a.steps:
    take=min(a.rollout,a.steps-done); batch,eps=collect(model,env,take,seed+done,cfg); episode_returns+=eps; loss=update(model,opt,batch,cfg); done+=take
    if done >= next_eval_step or done==a.steps:
     ev=evaluate(model,seed+10000+done,a.eval_episodes,.018,1)
     curves.append({'seed':seed,'model':name,'steps':done,**ev})
     while next_eval_step <= done: next_eval_step += a.eval_every
     print(f'{seed} {name} {done}/{a.steps} eval={ev}',flush=True)
   torch.save(model.state_dict(),out/f'{name}_seed{seed}.pt'); env.close()
   for scenario,speed,count in [('normal',.018,1),('fast',.03,1),('multi',.018,2)]:
    ev=evaluate(model,seed+20000+{'normal':0,'fast':100,'multi':200}[scenario],a.eval_episodes,speed,count)
    metrics.append({'seed':seed,'model':name,'scenario':scenario,'train_steps':done,**ev})
   del model,opt
 def save_csv(path,rows):
  with path.open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
 save_csv(out/'learning_curve_metrics.csv',curves); save_csv(out/'ood_metrics.csv',metrics); save_csv(out/'parameter_audit.csv',audits)
 summary={s:{m:{k:{'mean':float(np.mean([r[k] for r in metrics if r['scenario']==s and r['model']==m])),'std':float(np.std([r[k] for r in metrics if r['scenario']==s and r['model']==m]))} for k in ('return','dodge_rate','survival','squash_rate','mean_encounters')} for m in ('fly_wired','random_sparse','dense')} for s in ('normal','fast','multi')}
 (out/'benchmark_summary.json').write_text(json.dumps({'steps_per_seed_arm':a.steps,'seeds':a.seeds,'ood':summary},indent=2))
if __name__=='__main__':main()

