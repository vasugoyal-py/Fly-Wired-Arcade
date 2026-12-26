import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch

from fly_wired.connectome.baselines import (
    DenseMLPPolicy,
    RandomSparsePolicy,
    active_trainable_params,
)
from fly_wired.connectome.circuit import load_circuit
from fly_wired.models.bio_net import FlyWiredPolicy

DATA=Path(__file__).resolve().parents[1]/"data"/"processed"

def test_mask_and_shapes_survive_optimizer_step():
    c=load_circuit(DATA); m=FlyWiredPolicy(c); opt=torch.optim.Adam(m.parameters(),lr=1e-2)
    mask=m.adj_mask.bool(); opt.zero_grad(); logits,value,_=m(torch.randn(3,8)); (logits.square().mean()+value.square().mean()).backward(); opt.step()
    assert torch.count_nonzero(m.effective_weights()[~mask]) == 0
    assert logits.shape==(3,4) and value.shape==(3,)

def test_dale_signs():
    m=FlyWiredPolicy(load_circuit(DATA),dale=True); w=m.effective_weights(); mask=m.adj_mask.bool()
    assert torch.all(w[~mask]==0)
    assert torch.all(w[mask & (m.sign_mask>0)]>=0)
    assert torch.all(w[mask & (m.sign_mask<0)]<=0)

def test_random_edge_count_and_dense_parameter_match():
    c=load_circuit(DATA); bio=FlyWiredPolicy(c); rand=RandomSparsePolicy(c,seed=3); dense=DenseMLPPolicy(active_trainable_params(bio))
    assert rand.adj_mask.sum()==bio.adj_mask.sum()
    assert torch.equal(rand.adj_mask.sum(1),bio.adj_mask.sum(1))
    ratio=active_trainable_params(dense)/active_trainable_params(bio)
    assert abs(ratio-1)<=0.05


def test_dale_gradient_finite_nonvanishing_and_unsaturated():
    m=FlyWiredPolicy(load_circuit(DATA),dale=True); x=torch.randn(32,8); logits,value,h=m(x)
    (logits.square().mean()+value.square().mean()).backward(); grad=m.w_raw.grad
    assert torch.isfinite(grad).all() and grad.norm()>1e-7
    assert (h.abs()>.95).float().mean()<0.05

