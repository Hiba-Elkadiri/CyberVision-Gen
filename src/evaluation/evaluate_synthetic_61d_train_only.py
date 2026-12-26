"""Train-only quality, hard-constraint, counter-audit, and duplicate report for 61D samples."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import ks_2samp
from sklearn.neighbors import NearestNeighbors
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.evaluation.constraint_validator_v2 import validate_frame_v2
SCHEMA=json.loads((ROOT/"configs/plausibility_constraints_v2_2_proposed.json").read_text(encoding="utf-8"))
PARAMS=json.loads((ROOT/"data/splits/model_b_v2_preprocessing_parameters.json").read_text(encoding="utf-8"))
FEATURES=PARAMS["features"];MEAN=np.asarray([PARAMS["scaler_mean"][f] for f in FEATURES]);SCALE=np.asarray([PARAMS["scaler_scale"][f] for f in FEATURES])
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--tags",nargs="+",default=["A61_quality","Bv2_2_quality","C61_quality"]);ap.add_argument("--real-per-class",type=int,default=5000);args=ap.parse_args()
 tables=ROOT/"results/tables";out=tables/"synthetic_quality_61d_summary.csv"
 if out.exists():raise FileExistsError(out)
 # deterministic uniform reservoir sample from train_fit; no test access.
 rng=np.random.default_rng(4401);reservoir={c:(np.empty((0,61),np.float64),np.empty(0,np.float64)) for c in sorted(PARAMS["class_counts_fit"])}
 for chunk in pd.read_csv(ROOT/"data/processed/model_b_v2/train_fit.csv",usecols=FEATURES+["Label"],chunksize=50000,low_memory=False):
  labs=chunk.Label.astype(str).to_numpy();z=chunk[FEATURES].to_numpy(np.float64,copy=False)
  for c in np.unique(labs):
   x=z[labs==c];keys=rng.random(len(x));old,ok=reservoir[c];xx=np.concatenate((old,x));kk=np.concatenate((ok,keys))
   if len(xx)>args.real_per_class:ix=np.argpartition(kk,args.real_per_class-1)[:args.real_per_class];xx=xx[ix];kk=kk[ix]
   reservoir[c]=(xx,kk)
 real_native={c:x*SCALE+MEAN for c,(x,_) in reservoir.items()}
 rows=[];ks_rows=[];corr_rows=[];nearest_rows=[]
 for tag in args.tags:
  path=ROOT/"data/synthetic"/tag/f"{tag}_native.csv"
  if not path.exists():raise FileNotFoundError(path)
  syn=pd.read_csv(path,usecols=FEATURES+["Label"]);syn["Label"]=syn.Label.astype(str)
  if syn[FEATURES].shape[1]!=61 or not np.isfinite(syn[FEATURES].to_numpy(np.float64)).all():raise ValueError(f"Bad schema/nonfinite {tag}")
  val=validate_frame_v2(syn,SCHEMA)
  hard=val.records[(val.records.group=="__all__")&val.records.hard_constraint]
  audit=val.records[(val.records.group=="__all__")&(val.records.rule_type=="audit_event_count_upper_bound")]
  syn_std=((syn[FEATURES].to_numpy(np.float64)-MEAN)/SCALE).astype(np.float32)
  syn_hash={np.ascontiguousarray(r,dtype=np.float64).tobytes() for r in syn[FEATURES].to_numpy(np.float64)}
  synthetic_exact_dupes=int(len(syn_hash)<len(syn))
  train_dupes=0
  for chunk in pd.read_csv(ROOT/"data/processed/model_b_v2/train_fit.csv",usecols=FEATURES, chunksize=50000,low_memory=False):
   z=chunk[FEATURES].to_numpy(np.float64,copy=False);native=z*SCALE+MEAN
   train_dupes+=sum(np.ascontiguousarray(r,dtype=np.float64).tobytes() in syn_hash for r in native)
  real_std=np.concatenate([x[0] for x in reservoir.values()]).astype(np.float32)
  nn=NearestNeighbors(n_neighbors=1,algorithm="auto",n_jobs=1).fit(real_std)
  dist=nn.kneighbors(syn_std,return_distance=True)[0][:,0]
  # Compare each class against an equally sized deterministic real sample.
  for cls,g in syn.groupby("Label",sort=True):
   if cls not in real_native:raise ValueError(f"Unknown synthetic class {cls}")
   x=g[FEATURES].to_numpy(np.float64);r=real_native[cls];n=min(len(x),len(r))
   if not n:continue
   pick=np.random.default_rng(4401+len(cls)).choice(len(r),n,replace=False);rr=r[pick]
   for j,f in enumerate(FEATURES):
    ks_rows.append({"tag":tag,"class":cls,"feature":f,"n_real":n,"n_synthetic":len(x),"ks_statistic":float(ks_2samp(rr[:,j],x[:,j]).statistic),"ks_pvalue_descriptive_only":float(ks_2samp(rr[:,j],x[:,j]).pvalue)})
  rall=np.concatenate(list(real_native.values()));sall=syn[FEATURES].to_numpy(np.float64)
  rc=np.corrcoef(((rall-MEAN)/SCALE).T);sc=np.corrcoef(((sall-MEAN)/SCALE).T)
  corr_rows.append({"tag":tag,"feature_count":61,"correlation_frobenius":float(np.linalg.norm(sc-rc,"fro")),"correlation_frobenius_per_feature":float(np.linalg.norm(sc-rc,"fro")/61)})
  byclass=val.records[(val.records.group!="__all__")&val.records.hard_constraint]
  for cls in sorted(syn.Label.unique()):
   hard_cls=byclass[byclass.group==cls]
   count_rows=int((syn.Label==cls).sum())
   rows.append({"tag":tag,"class":cls,"synthetic_rows":count_rows,"invalid_rows":int(val.row_invalid[syn.Label.to_numpy()==cls].sum()),"invalid_rate":float(val.row_invalid[syn.Label.to_numpy()==cls].mean()),"hard_violation_count":int(hard_cls.violation_count.sum()),"counter_audit_violations":int(audit[audit.group==cls].violation_count.sum()),"sample_duplicate_rows":synthetic_exact_dupes,"train_exact_duplicate_rows":train_dupes})
  nearest_rows.append({"tag":tag,"synthetic_rows":len(syn),"invalid_rows":val.invalid_rows,"invalid_rate":val.invalid_rate,"unresolved_flow_iat_min_sentinels":val.unresolved_sentinel_count,"audit_counter_violations":int(audit.violation_count.sum()),"synthetic_exact_duplicate_rows":synthetic_exact_dupes,"train_exact_duplicate_rows":train_dupes,"nearest_real_distance_standardized_mean":float(dist.mean()),"nearest_real_distance_standardized_q05":float(np.quantile(dist,.05)),"nearest_real_distance_standardized_median":float(np.median(dist)),"nearest_real_distance_standardized_min":float(dist.min())})
 pd.DataFrame(rows).to_csv(tables/"synthetic_quality_61d_by_class.csv",index=False)
 pd.DataFrame(ks_rows).to_csv(tables/"synthetic_quality_61d_ks.csv",index=False)
 pd.DataFrame(corr_rows).to_csv(tables/"synthetic_quality_61d_correlations.csv",index=False)
 pd.DataFrame(nearest_rows).to_csv(out,index=False)
 print(json.dumps({"tags":args.tags,"outputs":[str(out),"results/tables/synthetic_quality_61d_by_class.csv","results/tables/synthetic_quality_61d_ks.csv","results/tables/synthetic_quality_61d_correlations.csv"],"test_csv_read":False},indent=2))
if __name__=="__main__":main()

