"""Fit the five classifier scenarios in canonical 61D space without opening test.csv."""
from __future__ import annotations
import json,sys
from pathlib import Path
import numpy as np,pandas as pd,joblib
from sklearn.ensemble import RandomForestClassifier
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.evaluation.smote import smote_balance
PARAMS=json.loads((ROOT/"data/splits/model_b_v2_preprocessing_parameters.json").read_text(encoding="utf-8"))
FEATURES=PARAMS["features"];TARGET=5000;SEED=42;CHUNK=50000
OUT=ROOT/"results/tables/classification_61d_protocol.json"
def sample_train():
 rng=np.random.default_rng(SEED);x={};keys={}
 for chunk in pd.read_csv(ROOT/"data/processed/model_b_v2/train_fit.csv",usecols=FEATURES+["Label"],chunksize=CHUNK,low_memory=False):
  labs=chunk.Label.astype(str).to_numpy();v=chunk[FEATURES].to_numpy(np.float32,copy=False)
  for c in np.unique(labs):
   rows=v[labs==c];p=rng.random(len(rows));old=x.get(c,np.empty((0,len(FEATURES)),np.float32));op=keys.get(c,np.empty(0,np.float64))
   merged=np.concatenate((old,rows));score=np.concatenate((op,p))
   if len(merged)>TARGET:
    ix=np.argpartition(score,TARGET-1)[:TARGET];merged=merged[ix];score=score[ix]
   x[c]=merged;keys[c]=score
 return x
def main():
 if OUT.exists():raise FileExistsError(OUT)
 classes=sorted(PARAMS["class_counts_fit"]);sample=sample_train()
 missing=set(classes)-set(sample)
 if missing:raise RuntimeError(f"Missing training classes: {missing}")
 counts={c:len(sample[c]) for c in classes}
 xr=np.concatenate([sample[c] for c in classes]);yr=np.concatenate([np.full(len(sample[c]),c,dtype=object) for c in classes])
 xsm,ysm,impl=smote_balance(xr,yr,TARGET,random_state=SEED,k_neighbors=5)
 scenarios={"real_only":(xr,yr),"real_smote":(xsm,ysm)}
 mean=np.asarray([PARAMS["scaler_mean"][f] for f in FEATURES]);scale=np.asarray([PARAMS["scaler_scale"][f] for f in FEATURES])
 for variant in ("A61","Bv2_2","C61"):
  path=ROOT/"data/synthetic"/f"{variant}_augmentation"/f"{variant}_augmentation_native.csv"
  if not path.exists():raise FileNotFoundError(f"Generate the train-only augmentation data first: {path}")
  syn=pd.read_csv(path,usecols=FEATURES+["Label"])
  syn["Label"]=syn.Label.astype(str)
  # Synthetic native values return to the same train-fit standardized feature space.
  sx=((syn[FEATURES].to_numpy(np.float64)-mean)/scale).astype(np.float32)
  sy=syn.Label.to_numpy(dtype=object)
  if not np.isfinite(sx).all():raise FloatingPointError(f"Nonfinite standardized synthetic values: {variant}")
  # Real minority counts are below target; only generated rows needed to reach target are retained.
  parts=[xr];labels=[yr]
  for c in classes:
   current=counts[c];need=max(0,TARGET-current);ix=np.flatnonzero(sy==c)
   if len(ix)<need:raise ValueError(f"{variant} needs {need} synthetic rows for {c}, got {len(ix)}")
   if need:parts.append(sx[ix[:need]]);labels.append(np.full(need,c,dtype=object))
  scenarios[f"real_{variant}"]=(np.concatenate(parts),np.concatenate(labels))
 model_cfg={"classifier":"RandomForestClassifier","parameters":{"n_estimators":100,"max_depth":20,"min_samples_leaf":2,"max_features":"sqrt","n_jobs":2,"random_state":SEED,"class_weight":None},"feature_count":len(FEATURES),"features":FEATURES,"seed":SEED,"cap_real_per_class":TARGET,"balanced_target_per_class":TARGET,"smote_implementation":impl,"smote_neighbors":5,"protocol":"same capped 61D train_fit rows and identical RF parameters; test is not read here; synthetic values are not repaired"}
 OUT.parent.mkdir(parents=True,exist_ok=True);records=[]
 for name,(xx,yy) in scenarios.items():
  if set(np.unique(yy))!=set(classes):raise ValueError(f"Scenario class mismatch: {name}")
  model=RandomForestClassifier(**model_cfg["parameters"]);model.fit(xx,yy)
  path=ROOT/"models"/f"random_forest_{name}_61d.joblib"
  if path.exists():raise FileExistsError(path)
  joblib.dump(model,path,compress=3)
  records.append({"scenario":name,"training_rows":int(len(yy)),"class_counts":{c:int((yy==c).sum()) for c in classes},"model":str(path.relative_to(ROOT))})
 model_cfg["scenarios"]=records;model_cfg["test_read"]=False;OUT.write_text(json.dumps(model_cfg,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
 print(json.dumps({"scenarios":[r["scenario"] for r in records],"models":len(records),"test_csv_read":False,"protocol":str(OUT)},indent=2))
if __name__=="__main__":main()

