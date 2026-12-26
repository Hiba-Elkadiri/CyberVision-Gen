import json
from pathlib import Path
import numpy as np
import torch
from src.models.conditional_wgan_gp_hybrid_v5 import HybridGeneratorV5,HybridCriticV5,gradient_penalty_continuous_only
from src.models.conditional_wgan_gp_hybrid_v3 import gradient_penalty_hybrid_v3
from src.representations.hybrid_prototypes_61d import BINARY_FLAGS,TRIPLETS,SignedAsinhTransform
from src.representations.matrix_8x8_61d import table_to_matrix,padding_mask
from src.evaluation.constraint_validator_v2 import validate_frame_v2
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
def setup_model():
 p=json.load(open(ROOT/'data/splits/model_b_v2_preprocessing_parameters.json')); names=p['features']; cont=tuple(f for f in names if f not in BINARY_FLAGS)
 t=SignedAsinhTransform(cont,np.linspace(.5,2.,len(cont))); m=HybridGeneratorV5(5,[f'c{i}' for i in range(12)],names,t,p['integer_features'],embedding_dim=4,hidden_dim=16)
 return p,names,t,m

def test_v5_all_triplet_states_mixed_rounding_order_and_equalities():
 p,names,t,m=setup_model(); states=torch.eye(4,dtype=torch.float64); z=torch.tensor([-1e-8,.49,.51,-20.],dtype=torch.float64); ratio=torch.tensor([-20.,0.,20.,.49],dtype=torch.float64)
 for label,features in TRIPLETS.items():
  anchor=torch.tensor([-100.2,.49,65534.7,-.51],dtype=torch.float64); low,mid,high=m._decode_triplet(anchor,z,ratio,states,features)
  assert torch.all(low<=mid) and torch.all(mid<=high)
  if all(f in p['integer_features'] for f in features):
   assert torch.equal(low,low.round()) and torch.equal(mid,mid.round()) and torch.equal(high,high.round())
  assert torch.equal(low[0],mid[0]) and torch.equal(mid[0],high[0])
  assert torch.equal(low[1],mid[1]) and high[1]>mid[1]
  assert low[2]<mid[2] and torch.equal(mid[2],high[2])
  assert low[3]<mid[3]<high[3]

def test_v5_full_native_e1_e2_matrix_gradient_and_seed():
 p,names,t,m=setup_model(); torch.manual_seed(42);z=torch.randn(12,5);y=torch.arange(12)
 for batch in (1,4,12):
  out=m.native_output(z[:batch],y[:batch]); assert out.shape==(batch,61)
  for f in p['integer_features']: assert torch.equal(out[:,names.index(f)],out[:,names.index(f)].round()),f
  for trip in TRIPLETS.values():
   lo,mid,hi=[out[:,names.index(f)] for f in trip]; assert torch.all(lo<=mid) and torch.all(mid<=hi)
 native=m.native_output(z,y)
 assert native.shape==(12,61);assert set(torch.unique(native[:,[names.index(f) for f in BINARY_FLAGS]]).tolist())<={0.,1.}
 frame=pd.DataFrame(native.detach().numpy(),columns=names);mat,mask=table_to_matrix(frame,names);assert mat.shape==(12,8,8);assert mask.dtype==torch.bool and int((~mask).sum())==3
 mixed,_,_,native_cont=m.forward_components(z,y);critic=HybridCriticV5(12);score=critic(mixed,y);gp=gradient_penalty_hybrid_v3(critic,mixed.detach(),mixed.detach()+.01,y)
 gp2=gradient_penalty_continuous_only(critic,mixed.detach(),mixed.detach()+.01,y,m.cont_idx)
 loss=score.mean()+gp+gp2;loss.backward()
 assert torch.isfinite(loss) and all(q.grad is None or torch.isfinite(q.grad).all() for q in m.parameters())
 torch.manual_seed(42);a=m.native_output(torch.randn(4,5),y[:4]);torch.manual_seed(42);b=m.native_output(torch.randn(4,5),y[:4]);assert torch.equal(a,b)

def test_v5_validator_detects_expected_synthetic_violation():
 schema=json.load(open(ROOT/'configs/plausibility_constraints_v2_2_proposed.json'));p,names,t,m=setup_model()
 # Reuse a model output, then inject one documented test violation into a copy.
 d=pd.DataFrame(m.native_output(torch.zeros(1,5),torch.zeros(1,dtype=torch.long)).detach().numpy(),columns=names);d['Label']='BENIGN'
 broken=d.copy();broken.loc[0,'Destination Port']=0.25
 assert validate_frame_v2(broken,schema).invalid_rows==1
