"""Generate a new versioned 61D synthetic table from A61/Bv2.2/C61 checkpoints; never reads test."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import numpy as np,pandas as pd,torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.models.conditional_wgan_gp_v2 import GeneratorV2
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--checkpoint",type=Path,required=True);ap.add_argument("--per-class",type=int,default=100);ap.add_argument("--purpose",choices=["quality","augmentation"],default="quality");ap.add_argument("--target-train-per-class",type=int,default=5000);ap.add_argument("--seed",type=int,default=1234);ap.add_argument("--tag",required=True);args=ap.parse_args()
 ck=args.checkpoint if args.checkpoint.is_absolute() else ROOT/args.checkpoint
 if not ck.exists():raise FileNotFoundError(ck)
 out=ROOT/"data/synthetic"/args.tag
 if out.exists():raise FileExistsError(out)
 state=torch.load(ck,map_location="cpu",weights_only=True);features=state["features"];classes=state["classes"];cfg=state["config"]
 if len(features)!=61:raise ValueError("Expected a 61D model checkpoint.")
 gen=GeneratorV2(int(cfg["latent_dim"]),len(classes),61,int(cfg["embedding_dim"]),int(cfg["hidden_dim"])).cpu()
 gen.load_state_dict(state["generator_state_dict"]);gen.eval()
 params=json.loads((ROOT/"data/splits/model_b_v2_preprocessing_parameters.json").read_text(encoding="utf-8"))
 means=np.asarray([params["scaler_mean"][f] for f in features],dtype=np.float64);scales=np.asarray([params["scaler_scale"][f] for f in features],dtype=np.float64)
 if args.purpose=="quality":
  counts={c:int(args.per_class) for c in classes}
 else:
  counts={c:max(0,args.target_train_per_class-min(int(params["class_counts_fit"][c]),args.target_train_per_class)) for c in classes}
 zs=[];ys=[]
 with torch.no_grad():
  for i,label in enumerate(classes):
   n=counts[label]
   if not n:continue
   rng=torch.Generator(device="cpu").manual_seed(args.seed+i)
   z=gen(torch.randn(n,int(cfg["latent_dim"]),generator=rng),torch.full((n,),i,dtype=torch.long)).numpy()
   zs.append(z);ys.extend([label]*n)
 if not zs:raise ValueError("No synthetic rows requested for the selected purpose and target.")
 z=np.concatenate(zs).astype(np.float32);raw=z.astype(np.float64)*scales+means
 std=pd.DataFrame(z.astype(np.float64),columns=features);std["Label"]=ys
 native=pd.DataFrame(raw,columns=features);native["Label"]=ys
 out.mkdir(parents=True,exist_ok=False);std_path=out/f"{args.tag}_standardized.csv";raw_path=out/f"{args.tag}_native.csv"
 std.to_csv(std_path,index=False,float_format="%.17g");native.to_csv(raw_path,index=False,float_format="%.17g")
 meta={"tag":args.tag,"checkpoint":str(ck.relative_to(ROOT)),"checkpoint_epoch":state["epoch"],"model_variant":state["model_variant"],"seed":args.seed,"purpose":args.purpose,"target_train_per_class":args.target_train_per_class if args.purpose=="augmentation" else None,"generated_class_counts":{c:ys.count(c) for c in classes},"classes":classes,"features":features,"inverse_scaler":"native=standardized_float32_promoted_to_float64 * fit_scale + fit_mean; no rounding or repair","test_read":False,"automatic_repair":False}
 (out/f"{args.tag}_metadata.json").write_text(json.dumps(meta,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
 print(json.dumps({"rows":len(native),"classes":len(set(ys)),"features":len(features),"raw":str(raw_path),"test_csv_read":False},indent=2))
if __name__=="__main__":main()

