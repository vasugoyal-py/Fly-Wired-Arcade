import sys
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from fly_wired.envs.fly_swatter_env import FlySwatterEnv


def trace(seed,action):
    env=FlySwatterEnv(swatter_speed=.018); obs,_=env.reset(seed=seed); out=[]
    while True:
        obs,r,t,tr,info=env.step(action); out.append((obs.copy(),r,t,tr,dict(info)))
        if t or tr:return out

def test_constant_action_same_seed_is_bit_identical():
    for seed in (7000,7001,7002,7003,7004):
        a,b=trace(seed,2),trace(seed,2)
        assert len(a)==len(b)
        for x,y in zip(a,b):
            assert np.array_equal(x[0],y[0]) and x[1:]==y[1:]
