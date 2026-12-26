"""B v2.2 preflight: 61D forward/backward probes, train-only, no optimizer or checkpoint writes."""
from __future__ import annotations
import hashlib,json,sys
from pathlib import Path
import numpy as np,pandas as pd,torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.evaluation.constraint_validator_v2 import validate_frame_v2
from src.models.conditional_wgan_gp_v2 import CriticV2,GeneratorV2
from src.models.plausibility_penalties_v2 import PlausibilityPenaltyV2,load_schema_v2
from src.training.model_b_v2_components import critic_objective,generator_objective,gradient_probe,assert_finite_gradients
SCHEMA_PATH=ROOT/"configs/plausibility_constraints_v2_2_proposed.json"
PARAM_PATH=ROOT/"data/splits/model_b_v2_preprocessing_parameters.json"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 torch.manual_seed(98765); schema=load_schema_v2(SCHEMA_PATH); params=json.loads(PARAM_PATH.read_text(encoding="utf-8")); fs=params["features"]; classes=sorted(params["class_counts_fit"])
 hashes={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/"models/model_a_conditional_wgan_gp.pt",ROOT/"models/model_b_conditional_wgan_gp.pt"]}
 rng=np.random.default_rng(123);reservoir={c:[] for c in classes}
 for chunk in pd.read_csv(ROOT/"data/processed/model_b_v2/train_fit.csv",usecols=fs+["Label"],chunksize=50000):
  for c,g in chunk.groupby("Label",sort=False):
   if c in reservoir and len(reservoir[c])<2:
    reservoir[c].extend(g[fs].head(2-len(reservoir[c])).to_numpy(dtype=np.float32).tolist())
  if all(len(v)==2 for v in reservoir.values()):break
 if any(len(v)!=2 for v in reservoir.values()):raise RuntimeError("Missing train_fit sample")
 labels=[c for c in classes for _ in range(2)];real=torch.tensor(np.asarray([r for c in classes for r in reservoir[c]],np.float32));y=torch.tensor([classes.index(c) for c in labels])
 gen=GeneratorV2(64,len(classes),61,32,256).eval();critic=CriticV2(len(classes),61,32,256).eval()
 names=("nonnegative","integer","bounds","min_mean_max","event_count_upper_bounds")
 weights={"nonnegative":1.,"integer":.1,"bounds":1.,"min_mean_max":.2,"event_count_upper_bounds":0.}
 enabled={k:True for k in names}
 penalty=PlausibilityPenaltyV2(schema,params["scaler_mean"],params["scaler_scale"],params["robust_scales"],weights,enabled,tau=.1,integer_gradient_floor=.1)
 obj=generator_objective(gen,critic,torch.randn(len(y),64),y,penalty);cl=critic_objective(critic,real,obj["generated"].detach(),y,lambda_gp=10.)
 probes=gradient_probe(obj["penalties"],obj["weighted_penalties"],obj["adversarial"],obj["generated"],gen)
 obj["generator_total"].backward();grads=assert_finite_gradients(gen)
 scalars=[obj["generator_total"],*obj["penalties"].values(),*obj["weighted_penalties"].values(),*cl.values()]
 if any(not torch.isfinite(x).all() for x in scalars) or not all(v["finite"] for v in probes.values()):raise FloatingPointError("Nonfinite preflight quantity")
 if obj["generated"].shape!=(len(labels),61) or critic(obj["generated"],y).shape!=(len(labels),):raise RuntimeError("Dimension check failed")
 # Strict real-data validation: first ten monitor rows per class, inverted in float64.
 monitor_parts=[]; remaining={c:10 for c in classes}
 for chunk in pd.read_csv(ROOT/"data/processed/model_b_v2/train_monitor.csv",usecols=fs+["Label"],chunksize=50000):
  chosen=[]
  for c,g in chunk.groupby("Label",sort=False):
   need=remaining.get(str(c),0)
   if need:
    take=g.head(need);chosen.append(take);remaining[str(c)]-=len(take)
  if chosen:monitor_parts.append(pd.concat(chosen,ignore_index=True))
  if all(n==0 for n in remaining.values()):break
 if any(remaining.values()):raise RuntimeError("Could not collect monitor rows per class")
 mon=pd.concat(monitor_parts,ignore_index=True)
 z=mon[fs].to_numpy(np.float64);raw=z*np.array([params["scaler_scale"][f] for f in fs],np.float64)+np.array([params["scaler_mean"][f] for f in fs],np.float64)
 frame=pd.DataFrame(raw,columns=fs);frame["Label"]=mon.Label.astype(str);vr=validate_frame_v2(frame,schema)
 if vr.invalid_rows:raise RuntimeError(f"Monitor real-data validation failed: {vr.invalid_rows}/{vr.rows}")
 # Counter rules are reported but cannot invalidate an otherwise valid row.
 candidate=schema["rules"]["audit_only"]["event_count_upper_bounds"][0]
 fixture={f:0. for f in fs};fixture["Label"]="fixture";fixture.update({"Total Fwd Packets":1.,"Fwd PSH Flags":2.})
 for f in schema["rules"]["conditional"]["init_window_sentinels"]["features"]:fixture[f]=-1.
 fr=validate_frame_v2(pd.DataFrame([fixture]),schema)
 if fr.invalid_rows or not (fr.records.rule_type=="audit_event_count_upper_bound").any():raise RuntimeError("Audit-only counter contract failed")
 after={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/"models/model_a_conditional_wgan_gp.pt",ROOT/"models/model_b_conditional_wgan_gp.pt"]}
 if hashes!=after:raise RuntimeError("Historical checkpoints changed")
 result={"status":"passed_v2_2_no_optimizer_preflight","feature_count":61,"classes":len(classes),"output_shape":list(obj["generated"].shape),"critic_shape":list(critic(obj["generated"],y).shape),"family_losses":{k:float(v.detach()) for k,v in obj["penalties"].items()},"weights":weights,"gradient_probes_finite":all(v["finite"] for v in probes.values()),"generator_gradient_norm":grads["generator_grad_l2_after_backward"],"monitor_rows":vr.rows,"monitor_invalid_rows":vr.invalid_rows,"counter_violation_fixture_invalid_rows":fr.invalid_rows,"counter_fixture_reported_audit_only":True,"checkpoint_hashes_before":hashes,"checkpoint_hashes_after":after,"optimizer_created":False,"optimizer_step":False,"checkpoint_saved":False,"test_csv_read":False}
 out=ROOT/"results/tables/model_b_v2_2_preflight.json";out.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8");print(json.dumps(result,indent=2,ensure_ascii=False))
if __name__=="__main__":main()

