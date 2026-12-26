"""Joint order-weight sensitivity; gradient-only, same seeded B v2.5 probes."""
from __future__ import annotations
import json,sys
from pathlib import Path
import numpy as np,pandas as pd,torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.training import calibrate_model_b_v2_weights as cal
from src.training.model_b_v2_components import generator_objective
from src.models.conditional_wgan_gp_v2 import CriticV2,GeneratorV2
from src.models.plausibility_penalties_v2 import PlausibilityPenaltyV2
from src.evaluation.constraint_validator_v2 import validate_frame_v2
SCHEMA=json.loads(cal.SCHEMA_PATH.read_text(encoding="utf-8"))
META=json.loads(cal.PARAM_PATH.read_text(encoding="utf-8"))
OUT=ROOT/"results/tables/model_b_v2_5_joint_order_sensitivity.csv"
def flat_norm(gs):
 vals=[g.detach().double().reshape(-1) for g in gs if g is not None]
 return float(torch.linalg.vector_norm(torch.cat(vals))) if vals else 0.0
def cosine(a,b):
 aa=a.detach().double().reshape(-1);bb=b.detach().double().reshape(-1)
 return float(torch.dot(aa,bb)/(torch.linalg.vector_norm(aa)*torch.linalg.vector_norm(bb)).clamp_min(1e-30))
def main():
 if OUT.exists():raise FileExistsError(OUT)
 features=META["features"]
 batches,classes,*_=cal.read_fit_sample_and_audit(features,META,SCHEMA)
 torch.manual_seed(cal.MODEL_SEED)
 gen=GeneratorV2(64,len(classes),len(features),32,256);critic=CriticV2(len(classes),len(features),32,256)
 gen.eval();critic.eval()
 weights={k:1.0 for k in ("nonnegative","integer","bounds","min_mean_max","event_count_upper_bounds")}
 enabled={k:True for k in weights}
 penalty=PlausibilityPenaltyV2(SCHEMA,META["scaler_mean"],META["scaler_scale"],META["robust_scales"],weights,enabled,tau=cal.TAU,integer_gradient_floor=cal.INTEGER_GRADIENT_FLOOR)
 params=tuple(p for p in gen.parameters() if p.requires_grad);rows=[]
 means=np.asarray([META["scaler_mean"][f] for f in features]);scales=np.asarray([META["scaler_scale"][f] for f in features])
 for i,((z64,labels),seed) in enumerate(zip(batches,cal.SEEDS),1):
  if z64.dtype!=np.float64:raise TypeError("Audit data must remain float64.")
  native=cal.inverse_train_fit_values(z64,features,META)
  frame=pd.DataFrame(native,columns=features);frame["Label"]=labels
  validation=validate_frame_v2(frame,SCHEMA)
  if validation.invalid_rows:raise RuntimeError("Corrected float64 train audit unexpectedly invalid.")
  y=torch.tensor([classes.index(label) for label in labels],dtype=torch.long)
  torch.manual_seed(seed);noise=torch.randn(len(y),64)
  obj=generator_objective(gen,critic,noise,y,penalty)
  adv=obj["adversarial"]
  adv_out=torch.autograd.grad(adv,obj["generated"],retain_graph=True)[0]
  adv_params=torch.autograd.grad(adv,params,retain_graph=True,allow_unused=True)
  weights0={"nonnegative":1.0,"integer":0.1,"bounds":1.0,"event_count_upper_bounds":0.5}
  for ow in [1.0,0.5,0.2,0.1]:
   w={**weights0,"min_mean_max":ow}
   total=adv+sum(w[k]*obj["penalties"][k] for k in w)
   gout,*gps=torch.autograd.grad(total,(obj["generated"],*params),retain_graph=True,allow_unused=True)
   row={"batch":i,"batch_seed":seed,"model_seed":cal.MODEL_SEED,"integer_weight":0.1,"counter_weight":0.5,"order_weight":ow,"other_weights":1.0,
        "generator_total_loss":float(total.detach()),"adversarial_loss":float(adv.detach()),
        "adversarial_output_gradient_l2":float(adv_out.detach().double().norm()),
        "adversarial_generator_gradient_l2":flat_norm(adv_params),
        "combined_gradient_output_l2":float(gout.detach().double().norm()),
        "combined_gradient_generator_l2":flat_norm(tuple(gps)),
        "combined_ratio_output":float(gout.detach().double().norm())/max(float(adv_out.detach().double().norm()),1e-12),
        "combined_ratio_generator":flat_norm(tuple(gps))/max(flat_norm(adv_params),1e-12),
        "combined_cosine_output_to_adversarial":cosine(gout,adv_out),
        "combined_cosine_generator_to_adversarial":cosine(torch.cat([g.detach().double().flatten() for g in gps if g is not None]),torch.cat([g.detach().double().flatten() for g in adv_params if g is not None])),
        "real_invalid_rows":validation.invalid_rows,"real_rows":validation.rows,
        "finite":bool(torch.isfinite(total).all() and torch.isfinite(gout).all() and all(g is None or torch.isfinite(g).all() for g in gps)),
        "has_nan":bool(torch.isnan(total).any() or torch.isnan(gout).any() or any(g is not None and torch.isnan(g).any() for g in gps)),
        "has_inf":bool(torch.isinf(total).any() or torch.isinf(gout).any() or any(g is not None and torch.isinf(g).any() for g in gps))}
   rows.append(row)
 pd.DataFrame(rows).to_csv(OUT,index=False,float_format="%.12g",encoding="utf-8")
 print(json.dumps({"output":str(OUT),"rows":len(rows),"batches":len(batches),"orders":[1,.5,.2,.1],"optimizer_created":False,"optimizer_step":False,"test_csv_read":False},indent=2))
if __name__=="__main__":main()

