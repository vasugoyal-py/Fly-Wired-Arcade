"""Synchronized Fly-Wired arcade viewer and reusable headless frame renderer."""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np
import pygame
import torch

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'src'))
from fly_wired.connectome.baselines import (
    DenseMLPPolicy,
    RandomSparsePolicy,
    active_trainable_params,
)
from fly_wired.connectome.circuit import load_circuit
from fly_wired.envs.fly_swatter_env import FlySwatterEnv
from fly_wired.models.bio_net import FlyWiredPolicy

MODELS=('fly_wired','random_sparse','dense')
NAMES={'fly_wired':'Fly-Wired','random_sparse':'Random-Sparse','dense':'Dense MLP'}
COLORS={'fly_wired':(36,135,218),'random_sparse':(238,139,47),'dense':(63,169,117)}

def load_policies(seed=11):
    c=load_circuit(ROOT/'data'/'processed'); result={}
    for name in MODELS:
        m=FlyWiredPolicy(c,dale=(name=='fly_wired')) if name=='fly_wired' else RandomSparsePolicy(c,seed=seed) if name=='random_sparse' else DenseMLPPolicy(active_trainable_params(FlyWiredPolicy(c,dale=True)))
        m.load_state_dict(torch.load(ROOT/'results'/f'{name}_seed{seed}_final.pt',map_location='cpu',weights_only=True)); m.eval(); result[name]=(m,c)
    return result

class Arcade:
    def __init__(self,seed=11,width=1440,height=760,headless=False):
        pygame.init(); self.seed=seed; self.width=width; self.height=height; self.headless=headless
        self.policies=load_policies(seed); self.envs=[]; self.obs=[]; self.infos=[]; self.done=[]; self.returns=[]
        self.panel_mode=3; self.slow=False; self.paused=False; self.sugar=False; self.blind=False; self.frame=0; self.jumped=[False]*3; self.last_jump=[-99]*3; self.reset()
        self.surface=pygame.Surface((width,height)); self.screen=None if headless else pygame.display.set_mode((width,height),pygame.RESIZABLE); pygame.display.set_caption('Fly-Wired Arcade | Looming Escape Showdown')
        self.font=pygame.font.SysFont('segoeui',17); self.small=pygame.font.SysFont('segoeui',13); self.title=pygame.font.SysFont('segoeui',24,bold=True)
    def reset(self):
        self.envs=[FlySwatterEnv(swatter_speed=.018,swatter_count=1,enable_sugar=self.sugar) for _ in MODELS]; self.obs=[]; self.infos=[]; self.done=[]; self.returns=[]
        for e in self.envs:
            o,i=e.reset(seed=self.seed); self.obs.append(o); self.infos.append(i); self.done.append(False); self.returns.append(0.)
        self.frame=0; self.jumped=[False]*3; self.last_jump=[-99]*3
    def step(self):
        self.frame+=1
        for i,name in enumerate(MODELS):
            if self.done[i]:continue
            model,_=self.policies[name]; inp=self.obs[i].copy()
            if self.blind:inp[:4]=0
            with torch.no_grad():logits,_,_h=model(torch.as_tensor(inp,dtype=torch.float32))
            action=int(logits.argmax(-1).item()); self.jumped[i]=action==3 and self.envs[i].cooldown==0
            if self.jumped[i]:self.last_jump[i]=self.frame
            self.obs[i],reward,term,trunc,info=self.envs[i].step(action); self.returns[i]+=reward; self.infos[i]=info; self.done[i]=term or trunc
    def draw(self,target=None):
        surf=target or self.surface; w,h=surf.get_size(); surf.fill((12,19,31)); header=pygame.Rect(0,0,w,58); pygame.draw.rect(surf,(17,29,47),header)
        surf.blit(self.title.render('FLY-WIRED ARCADE',True,(235,245,255)),(22,12)); surf.blit(self.small.render('FAFB v783  ?  synchronized looming-escape policies  ?  [1/2/3] panels  [Space/S] pause/slow  [R] restart  [G] sugar  [B] blindfold',True,(156,183,208)),(23,39))
        visible=[0,1] if self.panel_mode==2 else [0,2] if self.panel_mode==1 else [0,1,2]
        gap=12; top=70; bottom=18; pw=(w-gap*(len(visible)+1))//len(visible); ph=h-top-bottom
        for col,idx in enumerate(visible):
            x=gap+col*(pw+gap); rect=pygame.Rect(x,top,pw,ph); pygame.draw.rect(surf,(23,36,53),rect,border_radius=12); pygame.draw.rect(surf,(55,77,102),rect,1,border_radius=12)
            self._draw_panel(surf,rect,idx)
        if self.screen is not None:
            if self.screen.get_size()!=surf.get_size(): self.screen=pygame.display.set_mode(surf.get_size(),pygame.RESIZABLE)
            self.screen.blit(surf,(0,0)); pygame.display.flip()
        return surf
    def _draw_panel(self,surf,rect,idx):
        name=MODELS[idx]; x,y=rect.topleft; w,h=rect.size; env=self.envs[idx]
        pygame.draw.rect(surf,COLORS[name],(x+12,y+10,5,26),border_radius=3); surf.blit(self.font.render(NAMES[name],True,(240,246,252)),(x+26,y+10))
        active=8139 if name=='dense' else 8131; sparsity=0 if name=='dense' else 100*(1-2992/(437*436))
        surf.blit(self.small.render(f'{active:,} active params  ?  {sparsity:.2f}% topology sparse' if name!='dense' else f'{active:,} active params  ?  dense',True,(163,184,206)),(x+26,y+34))
        arena=pygame.Rect(x+13,y+62,w-26,int((h-150)*.67)); pygame.draw.rect(surf,(203,220,204),arena,border_radius=7); pygame.draw.rect(surf,(123,160,145),arena,2,border_radius=7)
        for gx in range(1,5):pygame.draw.line(surf,(190,210,196),(arena.left+gx*arena.width//5,arena.top),(arena.left+gx*arena.width//5,arena.bottom),1)
        for gy in range(1,4):pygame.draw.line(surf,(190,210,196),(arena.left,arena.top+gy*arena.height//4),(arena.right,arena.top+gy*arena.height//4),1)
        def xy(point):return (int(arena.left+point[0]*arena.width),int(arena.top+point[1]*arena.height))
        for sw in env.swatters:
            if not sw['active']:continue
            sx,sy=xy(sw['pos']); rad=max(4,int(sw['radius']*arena.width)); shadow=pygame.Surface((rad*4,rad*4),pygame.SRCALPHA); pygame.draw.ellipse(shadow,(229,64,56,55),(0,rad,rad*4,rad*2)); surf.blit(shadow,(sx-rad*2,sy-rad)); pygame.draw.circle(surf,(176,49,49),(sx,sy),max(3,rad//2)); pygame.draw.circle(surf,(255,110,95),(sx,sy),max(3,rad//2),1)
        if env.sugar is not None:pygame.draw.circle(surf,(246,194,61),xy(env.sugar),7); pygame.draw.circle(surf,(255,240,164),xy(env.sugar),3)
        fx,fy=xy(env.fly); angle=env.heading; forward=np.array([math.cos(angle),math.sin(angle)]); side=np.array([-forward[1],forward[0]])
        if self.frame-self.last_jump[idx]<8:
            for k in range(1,5): pygame.draw.circle(surf,(83,210,250),(fx-int(forward[0]*k*6),fy-int(forward[1]*k*6)),max(1,5-k))
        flap=math.sin(self.frame*.8)*4; wing1=(fx+int(side[0]*9),fy+int(side[1]*9)); wing2=(fx-int(side[0]*9),fy-int(side[1]*9)); pygame.draw.ellipse(surf,(248,250,236),pygame.Rect(wing1[0]-7,wing1[1]-5-int(flap),14,10)); pygame.draw.ellipse(surf,(248,250,236),pygame.Rect(wing2[0]-7,wing2[1]-5+int(flap),14,10)); end=(fx+int(forward[0]*12),fy+int(forward[1]*12)); pygame.draw.line(surf,(26,48,60),(fx,fy),end,4); pygame.draw.circle(surf,(35,57,67),(fx,fy),6)
        if env.squashed:pygame.draw.circle(surf,(255,70,65),(fx,fy),22,4)
        info=self.infos[idx]; status='SQUASHED' if env.squashed else 'ALIVE'; statcol=(245,95,83) if env.squashed else (107,230,162)
        sy=arena.bottom+12; lines=[f'{status}   step {env.step_count}/{env.max_steps}',f'dodges {info.get("dodges",0)}   encounters {info.get("encounters",0)}   jumps {info.get("jumps",0)}',f'return {self.returns[idx]:+.2f}   cooldown {env.cooldown}']
        surf.blit(self.small.render(lines[0],True,statcol),(x+16,sy)); surf.blit(self.small.render(lines[1],True,(224,234,244)),(x+16,sy+19)); surf.blit(self.small.render(lines[2],True,(160,185,207)),(x+16,sy+37))
        if idx==0:self._draw_brain(surf,pygame.Rect(x+13,sy+61,w-26,max(90,h-(sy-y)-72)),self.obs[idx],self.policies[name][1],self.frame)
    def _draw_brain(self,surf,rect,obs,c,frame):
        pygame.draw.rect(surf,(14,24,38),rect,border_radius=8); pygame.draw.rect(surf,(54,78,103),rect,1,border_radius=8); surf.blit(self.small.render('LIVE BRAIN ACTIVITY  ?  LC4 / LPLC2 ? interneurons ? DNs',True,(207,225,239)),(rect.x+8,rect.y+5))
        names=['LPLC2 L','LPLC2 R','LC4 L','LC4 R','Interneurons','DNp01 / DNs']; vals=[obs[0],obs[1],obs[2],obs[3],0,0]
        inp=obs.copy()
        if self.blind:inp[:4]=0
        circuit=self.policies['fly_wired'][1]
        with torch.no_grad():_,_,h=self.policies['fly_wired'][0](torch.as_tensor(inp,dtype=torch.float32))
        hn=h[0].numpy(); n=circuit.neurons
        vals[4]=float(np.mean(np.abs(hn[n.role.to_numpy()=='interneuron'])))
        dn=n.cell_type.isin(['DNp01','DNa01','DNa02','DNp02','DNp04','DNp06','DNp11']) & (n.role=='descending'); vals[5]=float(np.mean(np.abs(hn[np.asarray(dn)])))
        avail=max(1,rect.height-30); colw=(rect.width-16)//len(names); bh=max(15,avail-34)
        for i,(label,val) in enumerate(zip(names,vals)):
            bx=rect.x+8+i*colw; by=rect.y+25; pygame.draw.rect(surf,(42,57,73),(bx,by,colw-8,bh),border_radius=3); fill=int((colw-8)*np.clip(val,0,1)); pygame.draw.rect(surf,(56,210,145) if i in (4,5) else (65,171,226),(bx,by,fill,bh),border_radius=3); surf.blit(self.small.render(label,True,(173,197,216)),(bx,by+bh+2))
    def run(self):
        clock=pygame.time.Clock(); running=True
        while running:
            for event in pygame.event.get():
                if event.type==pygame.QUIT:running=False
                elif event.type==pygame.VIDEORESIZE:
                    self.width=max(900,event.w); self.height=max(560,event.h)
                    self.surface=pygame.Surface((self.width,self.height))
                    self.screen=pygame.display.set_mode((self.width,self.height),pygame.RESIZABLE)
                elif event.type==pygame.KEYDOWN:
                    if event.key==pygame.K_ESCAPE:running=False
                    elif event.key==pygame.K_1:self.panel_mode=1
                    elif event.key==pygame.K_2:self.panel_mode=2
                    elif event.key==pygame.K_3:self.panel_mode=3
                    elif event.key==pygame.K_SPACE:self.paused=not self.paused
                    elif event.key==pygame.K_s:self.slow=not self.slow
                    elif event.key==pygame.K_r:self.reset()
                    elif event.key==pygame.K_g:self.sugar=not self.sugar; self.reset()
                    elif event.key==pygame.K_b:self.blind=not self.blind
            if not self.paused and (not self.slow or self.frame%4==0):self.step()
            self.draw(); clock.tick(30 if not self.slow else 15)
        pygame.quit()

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--seed',type=int,default=22); ap.add_argument('--headless',action='store_true'); ap.add_argument('--frames',type=int,default=0); a=ap.parse_args()
    if a.headless:os.environ['SDL_VIDEODRIVER']='dummy'
    game=Arcade(a.seed,headless=a.headless)
    if a.frames:
        frames=[]
        for _ in range(a.frames):game.step(); frames.append(pygame.surfarray.array3d(game.draw()).transpose(1,0,2))
        return frames
    game.run()
if __name__=='__main__':main()
