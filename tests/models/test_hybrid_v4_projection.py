import numpy as np
import torch

from src.models.conditional_wgan_gp_hybrid_v4 import HybridGeneratorV4, straight_through_round
from src.representations.hybrid_prototypes_61d import SignedAsinhTransform


def test_ste_round_forward_exact_and_backward_identity():
    x=torch.tensor([1.2,-2.8],requires_grad=True)
    y=straight_through_round(x)
    assert torch.equal(y.detach(),torch.tensor([1.,-3.]))
    y.sum().backward()
    assert torch.equal(x.grad,torch.ones_like(x))


def test_v4_native_outputs_obey_declared_integer_and_support_sign_projection():
    binary=['SYN Flag Count','Fwd PSH Flags','PSH Flag Count','URG Flag Count']
    names=['x','count','signed']+[f'feature_{i}' for i in range(54)]+binary
    transform=SignedAsinhTransform(tuple(n for n in names if n not in binary),np.ones(57))
    model=HybridGeneratorV4(3,['a'],names,transform,['count'],['x','count'],embedding_dim=2,hidden_dim=8)
    noise=torch.randn(4,3); labels=torch.zeros(4,dtype=torch.long)
    _,continuous,logits=model.forward_components(noise,labels)
    native=model.native_from_components(continuous,logits,hard_binary=True,generator=torch.Generator().manual_seed(4))
    assert torch.equal(native[:,1],native[:,1].round())
    assert (native[:,0]>=0).all()
    # Negative support is deliberately retained for unresolved/signed features.
    assert torch.isfinite(native).all()
    native[:,2].sum().backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
