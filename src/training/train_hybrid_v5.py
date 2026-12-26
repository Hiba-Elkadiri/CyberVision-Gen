"""Guarded, train_fit-only A v5 WGAN-GP runner. Never reads monitor or test."""
from __future__ import annotations
import argparse, hashlib, json, random, sys, time
from pathlib import Path
from collections import Counter
import numpy as np, pandas as pd, torch, yaml
from torch import optim

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.models.conditional_wgan_gp_hybrid_v5 import HybridGeneratorV5,HybridCriticV5
from src.models.conditional_wgan_gp_hybrid_v3 import gradient_penalty_hybrid_v3
from src.training.train_hybrid_v3 import _fit_stream_samples,_sample_batch,available_ram_gib,file_sha256

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,default=ROOT/'configs/model_hybrid_v5_smoke.yaml');args=ap.parse_args()
 cfg=yaml.safe_load(args.config.read_text(encoding='utf-8'))
 if cfg.get('model')!='A' or cfg.get('device')!='cpu' or not cfg.get('training_enabled') or cfg.get('experiment_status')!='smoke_only':raise RuntimeError('Only explicit CPU A smoke configuration is accepted')
 steps=int(cfg['generator_updates']);
 if not 1<=steps<=40:raise ValueError('generator_updates must be between 1 and 40')
 if int(cfg['batch_size'])>8:raise ValueError('smoke batch size is capped at 8')
 if int(cfg.get('critic_updates_per_generator',0))!=1:raise ValueError('v5 smoke requires exactly one critic update per generator update')
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 ram=available_ram_gib()
 if ram<float(cfg['minimum_available_ram_gib']):raise MemoryError(f'RAM guard: {ram:.2f} GiB available')
 seed=int(cfg['seed']);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 params=json.loads((ROOT/cfg['feature_parameters']).read_text(encoding='utf-8'));features=params['features']
 # Exactly one authorized source path is opened; chunked reader never constructs test/monitor paths.
 class_arrays,class_counts,transform=_fit_stream_samples(ROOT/cfg['fit_data'],features,params,
   scale_sample_rows=int(cfg['scale_sample_rows']),rows_per_class=int(cfg['rows_per_class']),chunksize=int(cfg['chunksize']),seed=seed)
 classes=sorted(class_counts)
 if len(classes)!=12:raise ValueError(f'Expected 12 train_fit classes, got {len(classes)}')
 tensors={i:torch.from_numpy(class_arrays[c]) for i,c in enumerate(classes)}
 gen=HybridGeneratorV5(int(cfg['latent_dim']),classes,features,transform,params['integer_features'],int(cfg['embedding_dim']),int(cfg['hidden_dim'])).cpu()
 critic=HybridCriticV5(len(classes),61,int(cfg['embedding_dim']),int(cfg['hidden_dim'])).cpu()
 go=optim.Adam(gen.parameters(),lr=float(cfg['learning_rate']),betas=(0.,.9));co=optim.Adam(critic.parameters(),lr=float(cfg['learning_rate']),betas=(0.,.9))
 rng=np.random.default_rng(seed+101);probs=np.ones(len(classes))/len(classes);hist=[];start=time.perf_counter()
 for step in range(steps):
  if available_ram_gib()<float(cfg['minimum_available_ram_gib']):raise MemoryError('RAM guard before update')
  real,y=_sample_batch(tensors,probs,int(cfg['batch_size']),rng,torch.device('cpu'));z=torch.randn(len(y),int(cfg['latent_dim']))
  with torch.no_grad():fake=gen(z,y)
  co.zero_grad(set_to_none=True);wasser=critic(fake,y).mean()-critic(real,y).mean();gp=gradient_penalty_hybrid_v3(critic,real,fake,y);cl=wasser+float(cfg['lambda_gp'])*gp
  if not torch.isfinite(cl):raise FloatingPointError('non-finite critic loss')
  cl.backward()
  if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in critic.parameters()):raise FloatingPointError('non-finite critic gradient')
  co.step();go.zero_grad(set_to_none=True)
  for p in critic.parameters():p.requires_grad_(False)
  y2=torch.as_tensor(rng.choice(len(classes),size=int(cfg['batch_size']),p=probs),dtype=torch.long);z2=torch.randn(len(y2),int(cfg['latent_dim']));gl=-critic(gen(z2,y2),y2).mean()
  if not torch.isfinite(gl):raise FloatingPointError('non-finite generator loss')
  gl.backward();gn=float(torch.sqrt(sum(p.grad.detach().double().square().sum() for p in gen.parameters() if p.grad is not None)))
  if not np.isfinite(gn) or gn<=0 or any(p.grad is not None and not torch.isfinite(p.grad).all() for p in gen.parameters()):raise FloatingPointError('invalid generator gradients')
  for p in critic.parameters():p.requires_grad_(True)
  go.step();hist.append({'update':step+1,'critic_loss':float(cl.detach()),'wasserstein_term':float(wasser.detach()),'gradient_penalty':float(gp.detach()),'generator_loss':float(gl.detach()),'generator_grad_l2':gn,'ram_available_gib':available_ram_gib()})
 out=ROOT/cfg['checkpoint_dir'];history=ROOT/cfg['history_path']
 if out.exists() and any(out.iterdir()):raise FileExistsError(f'Refusing nonempty checkpoint directory: {out}')
 if history.exists():raise FileExistsError(f'Refusing existing history: {history}')
 protected={p:file_sha256(ROOT/p) for p in cfg['protected_checkpoints']};out.mkdir(parents=True,exist_ok=True)
 state={'experiment_id':cfg['experiment_id'],'model':'A_v5','feature_names':features,'classes':classes,'config':cfg,'generator_state_dict':gen.state_dict(),'critic_state_dict':critic.state_dict(),'asinh_feature_names':transform.feature_names,'asinh_scales':transform.scales.tolist(),'integer_features':params['integer_features'],'history':hist,'class_counts_train_fit':class_counts,'training_source':'train_fit only','from_scratch':True,'test_csv_read':False,'train_monitor_used':False}
 ck=out/'a_hybrid_v5_smoke.pt';torch.save(state,ck);after={p:file_sha256(ROOT/p) for p in protected}
 if after!=protected:raise RuntimeError('Protected checkpoint hash changed')
 result={'experiment_id':cfg['experiment_id'],'checkpoint':str(ck.relative_to(ROOT)),'updates':len(hist),'elapsed_seconds':time.perf_counter()-start,'ram_before_gib':ram,'ram_after_gib':available_ram_gib(),'classes':classes,'history':hist,'protected_sha256':protected,'protected_unchanged':True,'training_source':'train_fit only','test_csv_read':False}
 history.parent.mkdir(parents=True,exist_ok=True);history.write_text(json.dumps(result,indent=2,ensure_ascii=True)+'\n',encoding='utf-8');print(json.dumps({'checkpoint':result['checkpoint'],'updates':len(hist),'elapsed_seconds':result['elapsed_seconds'],'ram_after_gib':result['ram_after_gib']},indent=2))
if __name__=='__main__':main()
