"""Dense repeated looming-threat dodge task with swept collision detection."""
import math
import numpy as np
import gymnasium as gym
from gymnasium import spaces

class FlySwatterEnv(gym.Env):
    metadata={"render_modes":["rgb_array"],"render_fps":30}
    def __init__(self,render_mode=None,max_steps=500,swatter_speed=0.018,swatter_count=1,enable_sugar=False,strike_radius=.065,spawn_interval=50):
        super().__init__(); self.render_mode=render_mode; self.max_steps=max_steps; self.swatter_speed=swatter_speed; self.swatter_count=swatter_count; self.enable_sugar=enable_sugar; self.strike_radius=strike_radius; self.spawn_interval=spawn_interval
        self.action_space=spaces.Discrete(4); self.observation_space=spaces.Box(0,1,(8,),dtype=np.float32); self.jump_cooldown_max=35; self.reset()
    def _new_swatter(self):
        # Launch from boundary toward a slightly leading point on the fly trajectory.
        side=int(self.np_random.integers(4)); origin=np.array([self.np_random.uniform(0,1),self.np_random.uniform(0,1)])
        if side==0:origin[0]=-.08
        elif side==1:origin[0]=1.08
        elif side==2:origin[1]=-.08
        else:origin[1]=1.08
        lead=self.fly+self.np_random.uniform(2,5)*np.array([math.cos(self.heading),math.sin(self.heading)])*.018
        if self.np_random.random()<.25: lead+=self.np_random.normal(0,.12,2)
        vec=lead-origin; vec/=np.linalg.norm(vec)+1e-9
        return {"pos":origin,"vel":vec*min(self.swatter_speed,.12),"radius":.025,"active":True,"near":False,"counted":False}
    def _observe(self):
        th=np.zeros(2); rate=np.zeros(2)
        for s in self.swatters:
            if not s['active']:continue
            rel=s['pos']-self.fly; d=max(np.linalg.norm(rel),.015); eye=0 if rel[1]>=0 else 1; r=s['radius']
            th[eye]=max(th[eye],min(2*np.arctan(r/d)/(np.pi/2),1))
            rate[eye]=max(rate[eye],min(max(0,-np.dot(rel,s['vel'])/d)*2*r/(d*d+r*r)/2,1))
        wall_l=1-min(self.fly[0]/.5,1); wall_r=1-min((1-self.fly[0])/.5,1)
        sugar=0 if self.sugar is None else max(0,1-np.linalg.norm(self.sugar-self.fly)/.5)
        return np.array([*th,*rate,wall_l,wall_r,self.cooldown/self.jump_cooldown_max,sugar],np.float32)
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed); self.fly=np.array([.5,.5]); self.heading=0.; self.step_count=0; self.cooldown=0; self.dodges=0; self.encounters=0; self.jumps=0; self.squashed=False; self.swatters=[]; self.sugar=self.np_random.uniform(.15,.85,2) if self.enable_sugar else None
        for _ in range(self.swatter_count):self.swatters.append(self._new_swatter())
        return self._observe(),{}
    def step(self,action):
        if not self.action_space.contains(action):raise ValueError('invalid action')
        self.step_count+=1; rew=.002; self.cooldown=max(0,self.cooldown-1); threat=max(self._observe()[2:4])
        if action==1:self.heading-=.28
        elif action==2:self.heading+=.28
        elif action==3 and self.cooldown==0:
            self.cooldown=self.jump_cooldown_max; self.jumps+=1
            # Giant-fiber burst moves laterally away from the closest incoming swatter.
            threatener=max((s for s in self.swatters if s['active']),key=lambda s:-np.linalg.norm(s['pos']-self.fly),default=None)
            direction=np.array([-math.sin(self.heading),math.cos(self.heading)])
            if threatener is not None:
                away=self.fly-threatener['pos']; away/=np.linalg.norm(away)+1e-9
                if np.dot(direction,away)<0:direction=-direction
            self.fly+=direction*.32; rew+=.02 if threat>.08 else -.01
        elif action==3:rew-=.015
        self.fly+=np.array([math.cos(self.heading),math.sin(self.heading)])*.018; self.fly=np.clip(self.fly,.02,.98)
        if self.step_count%self.spawn_interval==0:
            for _ in range(self.swatter_count):self.swatters.append(self._new_swatter())
        for s in self.swatters:
            if not s['active']:continue
            old=s['pos'].copy(); s['pos']+=s['vel']; s['radius']+=.0004; seg=s['pos']-old; u=np.clip(np.dot(self.fly-old,seg)/(np.dot(seg,seg)+1e-12),0,1); d=np.linalg.norm(old+u*seg-self.fly)
            if d<self.strike_radius+s['radius']:
                s['active']=False; self.encounters+=int(not s['counted']); self.squashed=True; rew-=1.0
            elif d<.22 and not s['near']:
                s['near']=True; s['counted']=True; self.encounters+=1; self.dodges+=1; rew+=.25 if action==3 else .08
            elif np.any(s['pos']<-.15) or np.any(s['pos']>1.15):s['active']=False
        if self.enable_sugar and self.sugar is not None and np.linalg.norm(self.sugar-self.fly)<.07:rew+=.1; self.sugar=self.np_random.uniform(.15,.85,2)
        term=self.squashed; trunc=self.step_count>=self.max_steps; info={'encounters':self.encounters,'dodges':self.dodges,'jumps':self.jumps,'survival_steps':self.step_count,'squashed':self.squashed}
        return self._observe(),float(rew),term,trunc,info
    def render(self):
        im=np.full((256,256,3),245,np.uint8); x,y=(self.fly*255).astype(int); im[max(0,y-3):y+4,max(0,x-3):x+4]=[30,100,220]; return im
    def close(self):pass
