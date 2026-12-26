"""Joint grid over order weight and audit-only counter family; gradient probes only."""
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
SCHEMA=json.loads(cal.SCHEMA_PATH.read_text(encoding="utf-8"));META=json.loads(cal.PARAM_PATH.read_text(encoding="utf-8"))
OUT=ROOT/"results/tables/model_b_v2_5_joint_counter_order_sensitivity.csv"
def norm(gs):
 a=[g.detach().double().reshape(-1) for g in gs if g is not None]
 return float(torch.linalg.vector_norm(torch.cat(a))) if a else 0.0
def cos(a,b):
 x=a.detach().double().reshape(-1);y=b.detach().double().reshape(-1)
 return float(torch.dot(x,y)/(torch.linalg.vector_norm(x)*torch.linalg.vector_norm(y)).clamp_min(1e-30))
def main():
 if OUT.exists():raise FileExistsError(OUT)
 fs=META["features"];batches,classes,*_=cal.read_fit_sample_and_audit(fs,META,SCHEMA)
 torch.manual_seed(cal.MODEL_SEED);g=GeneratorV2(64,len(classes),len(fs),32,256);c=CriticV2(len(classes),len(fs),32,256);g.eval();c.eval()
 fam=("nonnegative","integer","bounds","min_mean_max","event_count_upper_bounds")
 p=PlausibilityPenaltyV2(SCHEMA,META["scaler_mean"],META["scaler_scale"],META["robust_scales"],{k:1. for k in fam},{k:True for k in fam},tau=cal.TAU,integer_gradient_floor=cal.INTEGER_GRADIENT_FLOOR)
 params=tuple(x for x in g.parameters() if x.requires_grad);rows=[]
 for bi,((z,labels),seed) in enumerate(zip(batches,cal.SEEDS),1):
  raw=cal.inverse_train_fit_values(z,fs,META);fr=pd.DataFrame(raw,columns=fs);fr["Label"]=labels;valid=validate_frame_v2(fr,SCHEMA)
  y=torch.tensor([classes.index(l) for l in labels]);torch.manual_seed(seed);obj=generator_objective(g,c,torch.randn(len(y),64),y,p)
  adv=obj["adversarial"];ga=torch.autograd.grad(adv,(obj["generated"],*params),retain_graph=True,allow_unused=True);advout=ga[0];advparams=ga[1:]
  for cw in [0.0,0.5]:
   for ow in [1.0,0.5,0.2,0.1]:
    w={"nonnegative":1.,"integer":.1,"bounds":1.,"min_mean_max":ow,"event_count_upper_bounds":cw}
    total=adv+sum(w[k]*obj["penalties"][k] for k in fam)
    gt=torch.autograd.grad(total,(obj["generated"],*params),retain_graph=True,allow_unused=True)
    gout,gparams=gt[0],gt[1:]
    rows.append({"batch":bi,"batch_seed":seed,"model_seed":cal.MODEL_SEED,"integer_weight":.1,"counter_weight":cw,"order_weight":ow,
     "nonnegative_weight":1.,"bounds_weight":1.,"generator_total_loss":float(total.detach()),
     "combined_gradient_output_l2":float(gout.detach().double().norm()),"combined_gradient_generator_l2":norm(gparams),
     "combined_ratio_output":float(gout.detach().double().norm())/max(float(advout.detach().double().norm()),1e-12),
     "combined_ratio_generator":norm(gparams)/max(norm(advparams),1e-12),
     "combined_cosine_output_to_adversarial":cos(gout,advout),
     "combined_cosine_generator_to_adversarial":cos(torch.cat([x.detach().double().flatten() for x in gparams if x is not None]),torch.cat([x.detach().double().flatten() for x in advparams if x is not None])),
     "real_invalid_rows":valid.invalid_rows,"real_rows":valid.rows,
     "finite":bool(torch.isfinite(total).all() and torch.isfinite(gout).all() and all(x is None or torch.isfinite(x).all() for x in gparams)),
     "has_nan":bool(torch.isnan(total).any() or torch.isnan(gout).any() or any(x is not None and torch.isnan(x).any() for x in gparams)),
     "has_inf":bool(torch.isinf(total).any() or torch.isinf(gout).any() or any(x is not None and torch.isinf(x).any() for x in gparams))})
 pd.DataFrame(rows).to_csv(OUT,index=False,float_format="%.12g",encoding="utf-8")
 print(json.dumps({"output":str(OUT),"rows":len(rows),"batches":8,"orders":[1,.5,.2,.1],"counter_weights":[0,.5],"optimizer_created":False,"optimizer_step":False,"test_csv_read":False},indent=2))
if __name__=="__main__":main()

