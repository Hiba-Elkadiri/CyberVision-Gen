"""Versioned 61D WGAN-GP training entrypoint for comparable A/B/C variants.

A61: base conditional WGAN-GP.
Bv2.2: A61 objective plus differentiable hard-rule penalties; event counters are audit-only.
C61: base objective with inverse-square-root class-frequency sampling.
Uses train_fit for all parameter updates and train_monitor only for monitoring.
"""
from __future__ import annotations
import argparse, hashlib, json, random, sys, time
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd, torch, yaml
from torch import optim
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.evaluation.constraint_validator_v2 import validate_frame_v2
from src.models.conditional_wgan_gp_v2 import GeneratorV2,CriticV2,gradient_penalty_v2
from src.models.plausibility_penalties_v2 import FAMILIES_V2,PlausibilityPenaltyV2,load_schema_v2
from src.training.model_b_v2_components import generator_objective,gradient_probe
def reservoir_by_class(path,features,cap,seed,chunksize):
 rng=np.random.default_rng(seed); rows={};keys={}
 for chunk in pd.read_csv(path,usecols=features+["Label"],chunksize=chunksize,low_memory=False):
  labels=chunk.Label.astype(str).to_numpy();values=chunk[features].to_numpy(np.float64,copy=False)
  for label in np.unique(labels):
   x=values[labels==label]; k=rng.random(len(x))
   ox=rows.get(label,np.empty((0,len(features)),dtype=np.float64));ok=keys.get(label,np.empty(0,dtype=np.float64))
   xx=np.concatenate((ox,x));kk=np.concatenate((ok,k))
   if len(xx)>cap:
    ix=np.argpartition(kk,cap-1)[:cap];xx=xx[ix];kk=kk[ix]
   rows[label]=xx;keys[label]=kk
 return rows,{c:len(x) for c,x in rows.items()}
def monitor_real(path,features,classes,per_class,chunksize):
 rem={c:per_class for c in classes};parts=[]
 for chunk in pd.read_csv(path,usecols=features+["Label"],chunksize=chunksize,low_memory=False):
  take=[]
  for c,g in chunk.groupby("Label",sort=False):
   c=str(c);n=rem.get(c,0)
   if n:take.append(g.head(n));rem[c]-=min(n,len(g))
  if take:parts.append(pd.concat(take,ignore_index=True))
  if all(x==0 for x in rem.values()):break
 if any(rem.values()):raise RuntimeError("Monitor sample incomplete")
 return pd.concat(parts,ignore_index=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--config",type=Path,default=ROOT/"configs/model_abc_61d_training_proposed.yaml");ap.add_argument("--model",choices=["A61","Bv2_2","C61"],required=True);args=ap.parse_args()
 cfg=yaml.safe_load(args.config.read_text(encoding="utf-8"))
 if not cfg.get("training_enabled",False):raise RuntimeError("Training disabled in proposal config.")
 variant=cfg["variants"][args.model];out=ROOT/variant["checkpoint"];hist=ROOT/variant["history"]
 for p in [out,hist]:
  if p.exists():raise FileExistsError(f"Refusing to overwrite versioned model output: {p}")
 seed=int(variant["seed"]);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 torch.use_deterministic_algorithms(True,warn_only=True)
 torch.set_num_threads(min(int(cfg["torch_threads"]),torch.get_num_threads()))
 requested_device=str(cfg.get("device","cpu"))
 if requested_device.startswith("cuda"):
  if not torch.cuda.is_available():raise RuntimeError("CUDA was requested by config but is unavailable; refusing silent CPU fallback.")
  device=torch.device(requested_device)
 else:device=torch.device("cpu")
 params=json.loads((ROOT/cfg["preprocessing_parameters"]).read_text(encoding="utf-8"));schema=load_schema_v2(ROOT/cfg["schema_path"])
 features=params["features"];classes=sorted(params["class_counts_fit"])
 if len(features)!=61 or features!=schema["feature_profile"]["model_features_v2"]:raise ValueError("Expected canonical 61D feature order.")
 data,counts=reservoir_by_class(ROOT/cfg["fit_data"],features,int(cfg["cap_per_class"]),seed+17,int(cfg["chunksize"]))
 if sorted(data)!=classes:raise ValueError("Fit classes differ from preprocessing metadata.")
 tensors={i:torch.from_numpy(data[c].astype(np.float32)).to(device) for i,c in enumerate(classes)}
 gen=GeneratorV2(int(cfg["latent_dim"]),len(classes),61,int(cfg["embedding_dim"]),int(cfg["hidden_dim"])).to(device)
 critic=CriticV2(len(classes),61,int(cfg["embedding_dim"]),int(cfg["hidden_dim"])).to(device)
 copt=optim.Adam(critic.parameters(),lr=float(cfg["learning_rate"]),betas=tuple(cfg["adam_betas"]))
 gopt=optim.Adam(gen.parameters(),lr=float(cfg["learning_rate"]),betas=tuple(cfg["adam_betas"]))
 pen=None;weights={k:0. for k in FAMILIES_V2}
 if args.model=="Bv2_2":
  lc=cfg["b_v2_2_weights"];weights.update(lc)
  if weights["event_count_upper_bounds"]!=0.:raise ValueError("v2.2 empirical counter monitors must have zero loss weight.")
  pen=PlausibilityPenaltyV2(schema,params["scaler_mean"],params["scaler_scale"],params["robust_scales"],weights,{k:True for k in weights},tau=float(cfg["tau"]),integer_gradient_floor=float(cfg["integer_gradient_floor"])).to(device)
 # C must use full train_fit class frequencies, not the capped reservoir counts;
 # otherwise a small pilot cap can make every class appear equally frequent.
 nclass=len(classes);freq=np.array([params["class_counts_fit"][c] for c in classes],dtype=np.float64)
 probs=np.ones(nclass)/nclass if args.model!="C61" else freq**(-float(cfg["c_rare_sampling_alpha"]));probs=probs/probs.sum()
 rng=np.random.default_rng(seed+1);batch=int(cfg["batch_size"]);latent=int(cfg["latent_dim"])
 def sample():
  ids=torch.as_tensor(rng.choice(nclass,size=batch,p=probs),device=device,dtype=torch.long)
  rows=torch.empty((batch,61),device=device)
  for ci,t in tensors.items():
   ix=torch.where(ids==ci)[0]
   if ix.numel():rows[ix]=t[torch.randint(len(t),(ix.numel(),),device=device)]
  return rows,ids
 monitor=monitor_real(ROOT/cfg["monitor_data"],features,classes,int(cfg["monitor_rows_per_class"]),int(cfg["chunksize"]))
 monitor_features=monitor[features].to_numpy(np.float64);monitor_labels=monitor.Label.astype(str).tolist()
 # exact model/scaler/checkpoint provenance stays attached to each new artifact
 original_ckpts={str(p):sha(ROOT/p) for p in cfg["protected_checkpoints"]}
 history=[];high_ratio_streak=0;started=time.time();epochs=int(cfg["epochs"]);steps=int(cfg["steps_per_epoch"]);ncrit=int(cfg["n_critic"])
 for epoch in range(1,epochs+1):
  gen.train();critic.train();stats=Counter();last_g=None
  for step in range(steps):
   for _ in range(ncrit):
    real,y=sample();noise=torch.randn(batch,latent,device=device)
    with torch.no_grad():fake=gen(noise,y)
    copt.zero_grad(set_to_none=True);sr=critic(real,y).mean();sf=critic(fake,y).mean()
    gp=gradient_penalty_v2(critic,real,fake,y);cw=sf-sr;cl=cw+float(cfg["lambda_gp"])*gp
    if not torch.isfinite(cl):raise FloatingPointError(f"{args.model}: critic loss nonfinite at epoch {epoch}")
    cl.backward()
    if not all(p.grad is None or torch.isfinite(p.grad).all() for p in critic.parameters()):raise FloatingPointError("Nonfinite critic gradient")
    copt.step();stats.update({"critic_n":1});stats["critic_total"]+=float(cl.detach());stats["critic_wasserstein"]+=float(cw.detach());stats["gradient_penalty"]+=float(gp.detach())
   _,y=sample();noise=torch.randn(batch,latent,device=device);gopt.zero_grad(set_to_none=True)
   if pen is None:
    fake=gen(noise,y);adv=-critic(fake,y).mean();loss=adv;ploss={}
   else:
    obj=generator_objective(gen,critic,noise,y,pen);fake=obj["generated"];adv=obj["adversarial"];loss=obj["generator_total"];ploss=obj["penalties"]
   if not torch.isfinite(loss):raise FloatingPointError(f"{args.model}: generator loss nonfinite at epoch {epoch}")
   loss.backward()
   grads=[p.grad for p in gen.parameters() if p.grad is not None]
   if not grads or any(not torch.isfinite(g).all() for g in grads):raise FloatingPointError("Nonfinite generator gradient")
   gn=float(torch.sqrt(sum(g.detach().double().square().sum() for g in grads)))
   if not np.isfinite(gn) or gn<=0:raise FloatingPointError("Zero or nonfinite generator gradient")
   gopt.step();last_g=(fake.detach(),y.detach())
   stats["generator_n"]+=1;stats["generator_adversarial"]+=float(adv.detach());stats["generator_total"]+=float(loss.detach());stats["generator_grad_l2"]+=gn
   for f,v in ploss.items():stats[f"penalty_{f}"]+=float(v.detach())
  row={"model":args.model,"epoch":epoch,"seed":seed,"sample_counts":counts,"class_frequency_reference":"full_train_fit_metadata","class_sampling_probabilities":probs.tolist(),"elapsed_seconds":time.time()-started}
  for k,v in stats.items():row[k]=v/stats[k.replace("_n","_n")] if k.endswith("_n") else v
  # Explicit average each accumulated metric by corresponding update count.
  row["critic_total"]=stats["critic_total"]/max(1,stats["critic_n"]);row["critic_wasserstein"]=stats["critic_wasserstein"]/max(1,stats["critic_n"]);row["gradient_penalty"]=stats["gradient_penalty"]/max(1,stats["critic_n"])
  row["generator_adversarial"]=stats["generator_adversarial"]/max(1,stats["generator_n"]);row["generator_total"]=stats["generator_total"]/max(1,stats["generator_n"]);row["generator_grad_l2"]=stats["generator_grad_l2"]/max(1,stats["generator_n"])
  for f in FAMILIES_V2:row[f"penalty_{f}"]=stats[f"penalty_{f}"]/max(1,stats["generator_n"])
  # One autograd.grad-only probe each epoch on fixed train-fit-derived generated noise.
  gen.eval();critic.eval();pn=torch.tensor(np.repeat(np.arange(nclass),2),device=device,dtype=torch.long);noise=torch.randn(len(pn),latent,device=device)
  if pen is None:
   pg=gen(noise,pn);padv=-critic(pg,pn).mean();p_losses={};p_weighted={}
  else:
   po=generator_objective(gen,critic,noise,pn,pen);pg=po["generated"];padv=po["adversarial"];p_losses=po["penalties"];p_weighted=po["weighted_penalties"]
  if p_losses:
   probe=gradient_probe(p_losses,p_weighted,padv,pg,gen);row["probe_families"]={k:{m:probe.get(f"loss_{k}",{}).get(m) for m in ("loss","ratio_output_to_adversarial","ratio_generator_to_adversarial","cosine_output_to_adversarial","cosine_generator_to_adversarial","finite","has_nan","has_inf")} for k in p_losses}
   ratios=[probe[f"loss_{k}"]["ratio_generator_to_adversarial"]*weights[k]
           for k in p_losses if weights[k]>0.0]
   alert=any(not np.isfinite(x) or x<float(cfg["gradient_alert_low"]) or x>float(cfg["gradient_alert_high"]) for x in ratios)
   high_ratio_streak=high_ratio_streak+1 if alert else 0
  else:row["probe_families"]={};high_ratio_streak=0
  row["gradient_alert_streak"]=high_ratio_streak
  if epoch%int(cfg["monitor_every_epochs"])==0 or epoch==epochs:
   with torch.no_grad():
    ys=torch.tensor([classes.index(c) for c in monitor_labels],device=device);z=gen(torch.randn(len(ys),latent,device=device),ys).cpu().numpy().astype(np.float64)
   native=z*np.array([params["scaler_scale"][f] for f in features])+np.array([params["scaler_mean"][f] for f in features])
   fr=pd.DataFrame(native,columns=features);fr["Label"]=monitor_labels;val=validate_frame_v2(fr,schema)
   row["monitor_rows"]=val.rows;row["monitor_invalid_rows"]=val.invalid_rows;row["monitor_invalid_rate"]=val.invalid_rate;row["monitor_sentinel_count"]=val.unresolved_sentinel_count
   row["monitor_hard_violations"]=val.records[(val.records.group=="__all__")&val.records.hard_constraint& (val.records.violation_count>0)][["rule_type","variable_or_relation","violation_count"]].to_dict("records")
   row["monitor_counter_audits"]=val.records[(val.records.group=="__all__")&(val.records.rule_type=="audit_event_count_upper_bound")&(val.records.violation_count>0)][["variable_or_relation","violation_count"]].to_dict("records")
  history.append(row);hist.parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(history).to_json(hist,orient="records",indent=2)
  print(f"{args.model} epoch {epoch}/{epochs}: G={row['generator_total']:.4f}, C={row['critic_total']:.4f}, GP={row['gradient_penalty']:.4f}, monitor_invalid={row.get('monitor_invalid_rate',float('nan')):.1%}",flush=True)
  if high_ratio_streak>=int(cfg["gradient_alert_consecutive_epochs"]):raise FloatingPointError("Penalty/adversarial gradient ratio outside configured band for consecutive epochs.")
  if epoch%int(cfg["checkpoint_every_epochs"])==0 or epoch==epochs:
   payload={"model_variant":args.model,"epoch":epoch,"generator_state_dict":gen.state_dict(),"critic_state_dict":critic.state_dict(),"config":cfg,"features":features,"classes":classes,"class_counts_reservoir":counts,"class_frequency_reference":"full_train_fit_metadata","class_sampling_probabilities":probs.tolist(),"seed":seed,"optimizer_steps":True,"optimizer_step_count":epoch*steps*(ncrit+1),"test_read":False}
   if pen is not None:payload["plausibility_state_dict"]=pen.state_dict();payload["plausibility_weights"]=weights
   dest=out.with_name(f"{out.stem}_epoch_{epoch:03d}{out.suffix}")
   if dest.exists():raise FileExistsError(dest)
   dest.parent.mkdir(parents=True,exist_ok=True)
   torch.save(payload,dest)
 if original_ckpts!={p:sha(ROOT/p) for p in original_ckpts}:raise RuntimeError("Protected historical checkpoint hash changed")
 print(json.dumps({"model":args.model,"checkpoint_pattern":str(out),"history":str(hist),"epochs_completed":len(history),"test_csv_read":False},indent=2))
if __name__=="__main__":main()

