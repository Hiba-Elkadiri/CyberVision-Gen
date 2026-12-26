"""One-pass, final-only evaluation on test.csv for frozen 61D classifiers.

Do not run before all generative/classifier artifacts and settings are frozen.
This is the only current-finalization script permitted to open test.csv.
"""
from __future__ import annotations
import json,sys
from pathlib import Path
import numpy as np,pandas as pd,joblib
from sklearn.metrics import confusion_matrix
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.data.prepare_model_b_v2_data import _load_raw_selected
PROTOCOL=ROOT/"results/tables/classification_61d_protocol.json"
OUT=ROOT/"results/tables/final_classification_61d.csv"
def main():
 if not PROTOCOL.exists():raise FileNotFoundError("Train-only classifier protocol missing; test remains closed.")
 if OUT.exists():raise FileExistsError("Refusing to evaluate or overwrite the final test results twice.")
 protocol=json.loads(PROTOCOL.read_text(encoding="utf-8"));classes=sorted(protocol["scenarios"][0]["class_counts"])
 if len(protocol["features"])!=61 or protocol.get("test_read") is not False:raise ValueError("Final 61D protocol is not frozen correctly.")
 models={}
 for rec in protocol["scenarios"]:
  name=rec["scenario"];path=ROOT/rec["model"]
  if not path.exists():raise FileNotFoundError(f"Missing frozen classifier {path}")
  models[name]=joblib.load(path)
 old=json.loads((ROOT/"data/splits/preprocessing_parameters.json").read_text(encoding="utf-8"))
 new=json.loads((ROOT/"data/splits/model_b_v2_preprocessing_parameters.json").read_text(encoding="utf-8"))
 old_features=old["selected_features"];features=protocol["features"]
 old_mean=np.asarray([old["scaler_mean"][f] for f in old_features]);old_scale=np.asarray([old["scaler_scale"][f] for f in old_features])
 new_mean=np.asarray([new["scaler_mean"][f] for f in features]);new_scale=np.asarray([new["scaler_scale"][f] for f in features])
 matrices={n:np.zeros((len(classes),len(classes)),dtype=np.int64) for n in models};idx={c:i for i,c in enumerate(classes)};total=0
 # Stream test exactly once. No fitting or model-selection code is called in this loop.
 for chunk in pd.read_csv(ROOT/"data/processed/test.csv",usecols=old_features+["Label"],chunksize=50000,low_memory=False):
  labels=chunk.Label.astype(str).to_numpy()
  unknown=set(labels)-set(classes)
  if unknown:raise ValueError(f"Unexpected test labels outside frozen training classes: {sorted(unknown)}")
  zold=chunk[old_features].to_numpy(dtype=np.float64,copy=False)
  raw=_load_raw_selected(chunk,old_features,features,old_mean,old_scale)
  x=((raw-new_mean)/new_scale).astype(np.float32)
  true=np.fromiter((idx[v] for v in labels),dtype=np.int64,count=len(labels))
  for name,model in models.items():
   pred=model.predict(x);pi=np.fromiter((idx[v] for v in pred),dtype=np.int64,count=len(pred))
   np.add.at(matrices[name],(true,pi),1)
  total+=len(chunk)
 summaries=[];per_class=[]
 train_counts=protocol["scenarios"][0]["class_counts"]
 rare=[c for c in classes if int(train_counts[c])<5000]
 for name,cm in matrices.items():
  tp=np.diag(cm).astype(float);support=cm.sum(1).astype(float);pred=cm.sum(0).astype(float)
  precision=np.divide(tp,pred,out=np.zeros_like(tp),where=pred>0);recall=np.divide(tp,support,out=np.zeros_like(tp),where=support>0)
  f1=np.divide(2*precision*recall,precision+recall,out=np.zeros_like(tp),where=(precision+recall)>0)
  summaries.append({"scenario":name,"accuracy":float(tp.sum()/cm.sum()),"macro_precision":float(precision.mean()),"macro_recall":float(recall.mean()),"macro_f1":float(f1.mean()),"rare_class_recall_mean":float(np.mean([recall[idx[c]] for c in rare])) if rare else None,"rare_classes":"; ".join(rare),"test_rows":int(cm.sum())})
  for j,c in enumerate(classes):per_class.append({"scenario":name,"class":c,"precision":precision[j],"recall":recall[j],"f1":f1[j],"support":int(support[j]),"is_rare":c in rare})
  path=ROOT/"results/tables"/f"confusion_matrix_{name}_61d.csv"
  if path.exists():raise FileExistsError(path)
  pd.DataFrame(cm,index=classes,columns=classes).to_csv(path)
 pd.DataFrame(summaries).to_csv(OUT,index=False);(ROOT/"results/tables/final_classification_61d_by_class.csv").write_text(pd.DataFrame(per_class).to_csv(index=False),encoding="utf-8")
 meta={"test_rows":total,"test_read_once":True,"models":list(models),"feature_count":61,"source_test":"data/processed/test.csv","used_for_training_selection_or_tuning":False,"test_used_for_legacy_64d_baseline_in_prior_project_history":True,"interpretation":"Confirmatory frozen evaluation in this pipeline; the file is not a historically pristine holdout because legacy results used it earlier."}
 (ROOT/"results/tables/final_classification_61d_metadata.json").write_text(json.dumps(meta,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
 print(json.dumps({"rows":total,"results":str(OUT),"models":len(models),"test_read_once":True},indent=2))
if __name__=="__main__":main()

