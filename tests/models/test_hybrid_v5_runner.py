import copy
import json
import numpy as np
import pandas as pd
import torch
from torch import optim
from src.models.conditional_wgan_gp_hybrid_v5 import HybridGeneratorV5,HybridCriticV5
from src.models.conditional_wgan_gp_hybrid_v3 import gradient_penalty_hybrid_v3
from src.representations.hybrid_prototypes_61d import BINARY_FLAGS,SignedAsinhTransform
from src.training.train_hybrid_v3 import _sample_batch
from src.training.train_hybrid_v3 import _fit_stream_samples

def _fixture():
 torch.set_num_threads(1);p=json.load(open('data/splits/model_b_v2_preprocessing_parameters.json'));names=p['features'];cont=[x for x in names if x not in BINARY_FLAGS]
 tr=SignedAsinhTransform(tuple(cont),np.ones(len(cont)));classes=[f'c{i}' for i in range(12)]
 g=HybridGeneratorV5(4,classes,names,tr,p['integer_features'],embedding_dim=4,hidden_dim=16);c=HybridCriticV5(12,61,4,16)
 return p,names,classes,g,c

def test_smoke_batch_sampling_has_expected_shape_and_labels():
 _,_,classes,_,_=_fixture();tensors={i:torch.randn(4,61) for i in range(12)}
 real,y=_sample_batch(tensors,np.ones(12)/12,8,np.random.default_rng(3),torch.device('cpu'))
 assert real.shape==(8,61) and y.shape==(8,) and y.min()>=0 and y.max()<12

def test_train_fit_loader_prepares_small_csv_fixture(tmp_path):
 p=json.load(open('data/splits/model_b_v2_preprocessing_parameters.json'));names=p['features'];rows=[]
 for lab in ('BENIGN','Bot'):
  for i in range(6):
   row={f:float(i+1) for f in names}
   for f in BINARY_FLAGS:row[f]=float(i%2)
   row['Label']=lab;rows.append(row)
 path=tmp_path/'fit_fixture.csv';pd.DataFrame(rows).to_csv(path,index=False)
 pars={'scaler_mean':{f:0. for f in names},'scaler_scale':{f:1. for f in names}}
 samples,counts,transform=_fit_stream_samples(path,names,pars,scale_sample_rows=8,rows_per_class=4,chunksize=5,seed=9)
 assert set(counts)=={'BENIGN','Bot'} and all(len(x)==4 for x in samples.values())
 assert all(x.shape==(4,61) for x in samples.values()) and np.isfinite(transform.scales).all()

def test_critic_generator_updates_gradients_and_temporary_checkpoint(tmp_path):
 p,names,classes,g,c=_fixture();real=torch.randn(8,61);labels=torch.arange(8)%12;z=torch.randn(8,4)
 go=optim.Adam(g.parameters(),lr=1e-4);co=optim.Adam(c.parameters(),lr=1e-4)
 before=copy.deepcopy(next(c.parameters()).detach());fake=g(z,labels).detach();co.zero_grad();loss=c(fake,labels).mean()-c(real,labels).mean()+10*gradient_penalty_hybrid_v3(c,real,fake,labels)
 assert torch.isfinite(loss);loss.backward();assert all(q.grad is None or torch.isfinite(q.grad).all() for q in c.parameters());co.step();assert not torch.equal(before,next(c.parameters()).detach())
 before=copy.deepcopy(next(g.parameters()).detach());go.zero_grad();gl=-c(g(z,labels),labels).mean();gl.backward();assert torch.isfinite(gl) and all(q.grad is None or torch.isfinite(q.grad).all() for q in g.parameters());go.step();assert not torch.equal(before,next(g.parameters()).detach())
 path=tmp_path/'checkpoint.pt';torch.save({'g':g.state_dict(),'c':c.state_dict(),'features':names,'classes':classes},path)
 state=torch.load(path,map_location='cpu',weights_only=True);g2=HybridGeneratorV5(4,classes,names,g.transform,p['integer_features'],4,16);g2.load_state_dict(state['g']);assert torch.equal(g(z,labels),g2(z,labels))

def test_smoke_config_is_a_only_bounded_and_train_fit_only():
 cfg=json.load(open('configs/model_hybrid_v5_smoke.yaml')) if False else open('configs/model_hybrid_v5_smoke.yaml',encoding='utf-8').read()
 assert 'model: A' in cfg and 'fit_data: data/processed/model_b_v2/train_fit.csv' in cfg
 assert 'generator_updates: 40' in cfg and 'train_monitor.csv' not in cfg and 'test.csv' not in cfg
