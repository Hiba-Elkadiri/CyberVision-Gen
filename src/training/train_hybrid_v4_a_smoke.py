"""Short A-only v4 smoke from scratch; reads train_fit.csv only."""
from __future__ import annotations

import argparse, hashlib, json, random, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch, yaml
from torch import optim

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.models.conditional_wgan_gp_hybrid_v3 import HybridCriticV3, gradient_penalty_hybrid_v3
from src.models.conditional_wgan_gp_hybrid_v4 import HybridGeneratorV4
from src.training.train_hybrid_v3 import _fit_stream_samples, _sample_batch, available_ram_gib, file_sha256


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--config',type=Path,default=ROOT/'configs/model_hybrid_v4_a_smoke.yaml'); a=ap.parse_args()
    c=yaml.safe_load(a.config.read_text(encoding='utf-8'))
    if c.get('experiment_status')!='a_only_smoke' or not c.get('training_enabled'):
        raise RuntimeError('Only the explicit A-only smoke config is accepted')
    ram=available_ram_gib()
    if ram < float(c['minimum_available_ram_gib']): raise MemoryError(f'RAM guard: {ram:.2f} GiB available')
    torch.set_num_threads(int(c['torch_threads'])); seed=int(c['seed']); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    params=json.loads((ROOT/c['preprocessing_parameters']).read_text(encoding='utf-8'))
    features=list(params['features']); audit=pd.read_csv(ROOT/c['support_audit']); audit=audit[audit.source.eq('train_fit')].set_index('feature')
    integer_features=list(params['integer_features'])
    # This support-based projection preserves signed columns with any observed negatives.
    nonnegative_features=[f for f in features if int(audit.loc[f,'negative_count'])==0]
    samples, counts, transform=_fit_stream_samples(ROOT/c['fit_data'],features,params,
        scale_sample_rows=int(c['asinh_scale_sample_rows']),rows_per_class=int(c['rows_per_class']),
        chunksize=int(c['chunksize']),seed=int(c['sample_seed']))
    classes=sorted(counts); tensors={i:torch.from_numpy(samples[name]) for i,name in enumerate(classes)}
    gen=HybridGeneratorV4(int(c['latent_dim']),classes,features,transform,integer_features,nonnegative_features,
        int(c['embedding_dim']),int(c['hidden_dim']))
    critic=HybridCriticV3(len(classes),61,int(c['embedding_dim']),int(c['hidden_dim']))
    go=optim.Adam(gen.parameters(),lr=float(c['learning_rate']),betas=(0.,.9)); co=optim.Adam(critic.parameters(),lr=float(c['learning_rate']),betas=(0.,.9))
    probs=np.ones(len(classes),dtype=np.float64)/len(classes); rng=np.random.default_rng(seed+101); history=[]; started=time.time()
    for step in range(int(c['steps'])):
        c_losses=[]; gps=[]
        for _ in range(int(c['n_critic'])):
            real, labels=_sample_batch(tensors,probs,int(c['batch_size']),rng,torch.device('cpu'))
            noise=torch.randn(len(labels),int(c['latent_dim']))
            with torch.no_grad(): fake=gen(noise,labels)
            co.zero_grad(set_to_none=True); wasser=critic(fake,labels).mean()-critic(real,labels).mean()
            gp=gradient_penalty_hybrid_v3(critic,real,fake,labels); loss=wasser+float(c['lambda_gp'])*gp
            if not torch.isfinite(loss): raise FloatingPointError('non-finite critic loss')
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in critic.parameters()): raise FloatingPointError('non-finite critic gradient')
            co.step(); c_losses.append(float(loss.detach())); gps.append(float(gp.detach()))
        _,labels=_sample_batch(tensors,probs,int(c['batch_size']),rng,torch.device('cpu')); noise=torch.randn(len(labels),int(c['latent_dim']))
        go.zero_grad(set_to_none=True)
        for p in critic.parameters(): p.requires_grad_(False)
        adv=-critic(gen(noise,labels),labels).mean()
        if not torch.isfinite(adv): raise FloatingPointError('non-finite generator loss')
        adv.backward(); grads=[p.grad for p in gen.parameters() if p.grad is not None]
        norm=float(torch.sqrt(sum(g.detach().double().square().sum() for g in grads)))
        if not grads or not np.isfinite(norm) or norm<=0 or any(not torch.isfinite(g).all() for g in grads): raise FloatingPointError('invalid generator gradients')
        for p in critic.parameters(): p.requires_grad_(True)
        go.step(); history.append({'step':step+1,'critic_loss':float(np.mean(c_losses)),'gradient_penalty':float(np.mean(gps)),'generator_adversarial':float(adv.detach()),'generator_grad_l2':norm})
    out=ROOT/c['checkpoint_dir']; hist=ROOT/c['history_path']
    if out.exists() and any(out.iterdir()): raise FileExistsError(f'Refusing non-empty output {out}')
    if hist.exists(): raise FileExistsError(f'Refusing to overwrite {hist}')
    protected={p:file_sha256(ROOT/p) for p in c['protected_checkpoints']}; out.mkdir(parents=True,exist_ok=True)
    state={'experiment_id':c['experiment_id'],'model_variant':'A_v4','epoch':0,'feature_names':features,'classes':classes,'config':c,
        'generator_state_dict':gen.state_dict(),'critic_state_dict':critic.state_dict(),'asinh_feature_names':transform.feature_names,
        'asinh_scales':transform.scales.tolist(),'integer_features':integer_features,'nonnegative_train_fit_features':nonnegative_features,
        'class_counts_train_fit':counts,'history':history,'training_source':'train_fit only','test_csv_read':False,'from_scratch':True}
    ck=out/'a_hybrid_v4_a_smoke.pt'; torch.save(state,ck)
    after={p:file_sha256(ROOT/p) for p in protected}
    if protected!=after: raise RuntimeError('Protected historical checkpoint hash changed')
    result={'experiment_id':c['experiment_id'],'checkpoint':str(ck.relative_to(ROOT)),'elapsed_seconds':time.time()-started,
        'available_ram_before_gib':ram,'available_ram_after_gib':available_ram_gib(),'steps':len(history),'classes':classes,
        'class_counts_train_fit':counts,'integer_features':integer_features,'nonnegative_projection_features':nonnegative_features,
        'history':history,'protected_checkpoint_sha256':protected,'protected_hashes_unchanged':True,'train_monitor_used_for_training':False,'test_csv_read':False}
    hist.parent.mkdir(parents=True,exist_ok=True); hist.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:result[k] for k in ['checkpoint','elapsed_seconds','steps','available_ram_before_gib','available_ram_after_gib','protected_hashes_unchanged','test_csv_read']},indent=2))
if __name__=='__main__': main()
