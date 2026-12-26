"""Isolated A v5 conditional WGAN-GP generator with native E5 triplet heads."""
from __future__ import annotations
from typing import Sequence
import torch
from torch import nn, autograd
from torch.nn import functional as F
from src.models.conditional_wgan_gp_hybrid_v3 import HybridCriticV3
from src.representations.hybrid_prototypes_61d import BINARY_FLAGS,TRIPLETS,SignedAsinhTransform,TripletCodec

def ste_round(x): return x+(torch.round(x)-x).detach()
def ste_floor(x): return x+(torch.floor(x)-x).detach()
def ste_ceil(x): return x+(torch.ceil(x)-x).detach()

class HybridGeneratorV5(nn.Module):
    """Native E5 decoder; integer groups use order-aware floor/ceil STE."""
    def __init__(self,latent_dim:int,classes:Sequence[str],feature_names:Sequence[str],transform:SignedAsinhTransform,
                 integer_features:Sequence[str],embedding_dim:int=32,hidden_dim:int=128,temperature:float=1.):
        super().__init__(); self.classes=tuple(classes);self.feature_names=tuple(feature_names);self.transform=transform
        self.integer_features=frozenset(integer_features);self.temperature=float(temperature)
        if len(self.feature_names)!=61 or set(BINARY_FLAGS)-set(self.feature_names):raise ValueError('v5 requires canonical 61D features and E2 flags')
        if any(set(t)-set(self.feature_names) for t in TRIPLETS.values()):raise ValueError('E5 triplet missing from feature map')
        self.continuous=tuple(f for f in self.feature_names if f not in BINARY_FLAGS);self.cont_idx=[self.feature_names.index(f) for f in self.continuous]
        self.binary_idx=[self.feature_names.index(f) for f in BINARY_FLAGS]
        self.triplet_map={k:tuple(v) for k,v in TRIPLETS.items()}; self.triplet_features={f for t in TRIPLETS.values() for f in t}
        self.free_features=tuple(f for f in self.continuous if f not in self.triplet_features)
        self.free_pos={f:i for i,f in enumerate(self.free_features)}
        self.embed=nn.Embedding(len(self.classes),embedding_dim)
        self.trunk=nn.Sequential(nn.Linear(latent_dim+embedding_dim,hidden_dim),nn.LayerNorm(hidden_dim),nn.ReLU(),nn.Linear(hidden_dim,hidden_dim),nn.LayerNorm(hidden_dim),nn.ReLU(),nn.Linear(hidden_dim,hidden_dim//2),nn.LayerNorm(hidden_dim//2),nn.ReLU())
        h=hidden_dim//2;self.free_head=nn.Linear(h,len(self.free_features));self.binary_head=nn.Linear(h,4)
        self.triplet_heads=nn.ModuleDict({k:nn.Linear(h,7) for k in self.triplet_map})
        if tuple(transform.feature_names)!=self.continuous: raise ValueError('E1 feature order mismatch')
        self.scale={f:float(transform.scales[i]) for i,f in enumerate(self.continuous)}

    def forward_components(self,z,labels):
        h=self.trunk(torch.cat([z,self.embed(labels)],1)); free=self.free_head(h); binlog=self.binary_head(h)
        native={f:None for f in self.continuous}
        # Invert free E1 coordinates in a full ordered vector to reuse stable float64 transform.
        transformed=torch.zeros((len(z),len(self.continuous)),dtype=torch.float64,device=z.device)
        for f,i in self.free_pos.items(): transformed[:,self.continuous.index(f)]=free[:,i].double()
        inv=self.transform.inverse_transform_torch(transformed)
        for f in self.free_features:
            value=inv[:,self.continuous.index(f)]
            # The free head also contains declared integer variables. Quantize
            # their native values in the forward pass, with identity STE backward.
            native[f]=ste_round(value) if f in self.integer_features else value
        for name,features in self.triplet_map.items():
            a=self.triplet_heads[name](h); j0,j1,j2=map(self.continuous.index,features)
            anchor=self.scale[features[0]]*torch.sinh(a[:,0].double())
            probs=torch.softmax(a[:,1:5].double()/self.temperature,dim=-1); hard=F.one_hot(probs.argmax(-1),4).double(); state=hard-probs.detach()+probs
            vals=self._decode_triplet(anchor,a[:,5].double(),a[:,6].double(),state,features)
            for f,x in zip(features,vals):native[f]=x
        native_cont=torch.stack([native[f] for f in self.continuous],dim=1)
        transformed_out=self.transform.transform_torch(native_cont).to(z.dtype)
        mixed=torch.zeros((len(z),61),dtype=z.dtype,device=z.device);mixed[:,self.cont_idx]=transformed_out
        mixed[:,self.binary_idx]=torch.sigmoid(binlog)
        return mixed,transformed_out,binlog,native_cont

    def _decode_triplet(self,anchor,raw_delta,raw_ratio,state,features):
        # Canonical state bits: 0=all equal, 1=min=mean, 2=mean=max, 3=all distinct.
        is_integer=all(f in self.integer_features for f in features)
        if is_integer:
            m=ste_round(anchor); delta=1.0+ste_round(F.softplus(raw_delta))
            r=torch.sigmoid(raw_ratio); s0,s1,s2,s3=[state[:,i] for i in range(4)]
            low=m
            mid=m+(s2+s3)*delta
            high=m+(s1+s3)*delta
            return low,mid,high
        # Mixed packet/IAT groups: integer min/max, continuous mean.
        if features[0] in self.integer_features and features[2] in self.integer_features:
            m=ste_round(anchor); delta=1.0+ste_round(F.softplus(raw_delta)); r=torch.sigmoid(raw_ratio)
            s0,s1,s2,s3=[state[:,i] for i in range(4)]
            low=m
            mid=m+(s2*delta)+(s3*r*delta)
            high=m+(s1*delta)+(s2*delta)+(s3*delta)
            return low,mid,high
        # Continuous groups (Active, Idle): independent positive native gaps.
        g1=F.softplus(raw_delta)*self.scale[features[1]]
        g2=F.softplus(raw_ratio)*self.scale[features[2]]
        s0,s1,s2,s3=[state[:,i] for i in range(4)]
        return anchor,anchor+(s2+s3)*g1,anchor+(s2+s3)*g1+(s1+s3)*g2

    def forward(self,z,labels): return self.forward_components(z,labels)[0]

    def native_output(self,z,labels,*,hard_binary=True):
        _,_,logits,native_cont=self.forward_components(z,labels)
        out=torch.zeros((len(z),61),dtype=native_cont.dtype,device=z.device);out[:,self.cont_idx]=native_cont
        bits=(logits>=0).to(native_cont.dtype) if hard_binary else torch.sigmoid(logits).to(native_cont.dtype)
        out[:,self.binary_idx]=bits
        return out

class HybridCriticV5(HybridCriticV3): pass

def gradient_penalty_continuous_only(critic,real,fake,labels,continuous_indices):
    alpha=torch.rand((len(real),1),device=real.device,dtype=real.dtype); x=(alpha*real+(1-alpha)*fake).detach()
    idx=torch.as_tensor(continuous_indices,device=x.device); x=x.clone().requires_grad_(True)
    score=critic(x,labels); grad=autograd.grad(score.sum(),x,create_graph=True)[0]
    # Penalize only continuous coordinates; discrete coordinates remain interpolated but excluded from the norm.
    norm=grad[:,idx].reshape(len(x),-1).norm(2,dim=1)
    return (norm-1).square().mean()
