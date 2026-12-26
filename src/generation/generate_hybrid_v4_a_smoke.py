"""Generate A-only v4 smoke examples; no data partition is read."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import numpy as np,pandas as pd,torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.models.conditional_wgan_gp_hybrid_v4 import HybridGeneratorV4
from src.representations.hybrid_prototypes_61d import SignedAsinhTransform

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--per-class',type=int,default=5);ap.add_argument('--seed',type=int,default=20261220);ap.add_argument('--output',type=Path,default=Path('data/synthetic/hybrid_v4_a_smoke_20261219'));a=ap.parse_args()
 if a.per_class<5:raise ValueError('At least five samples per class are required')
 out=a.output if a.output.is_absolute() else ROOT/a.output
 if out.exists():raise FileExistsError(f'Refusing to overwrite {out}')
 state=torch.load(ROOT/'models/experiments/hybrid_v4_a_smoke/a_hybrid_v4_a_smoke.pt',map_location='cpu',weights_only=True)
 transform=SignedAsinhTransform(tuple(state['asinh_feature_names']),np.asarray(state['asinh_scales'],dtype=np.float64));c=state['config']
 gen=HybridGeneratorV4(int(c['latent_dim']),state['classes'],state['feature_names'],transform,state['integer_features'],state['nonnegative_train_fit_features'],int(c['embedding_dim']),int(c['hidden_dim']))
 gen.load_state_dict(state['generator_state_dict']);gen.eval();rows=[];labels=[]
 with torch.no_grad():
  for i,label in enumerate(state['classes']):
   rng=torch.Generator().manual_seed(a.seed+i);noise=torch.randn(a.per_class,int(c['latent_dim']),generator=rng);ids=torch.full((a.per_class,),i,dtype=torch.long)
   _,cont,logits=gen.forward_components(noise,ids);native=gen.native_from_components(cont,logits,hard_binary=True,generator=rng)
   rows.append(native.numpy());labels.extend([label]*a.per_class)
 values=np.concatenate(rows);frame=pd.DataFrame(values,columns=state['feature_names']);frame['Label']=labels
 out.mkdir(parents=True,exist_ok=False);csv=out/'a_native.csv';frame.to_csv(csv,index=False,float_format='%.17g')
 meta={'experiment_id':state['experiment_id'],'rows':len(frame),'per_class':a.per_class,'classes':state['classes'],'native_csv':str(csv.relative_to(ROOT)),'from_scratch':True,'post_generation_repair':False,'test_csv_read':False}
 (out/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8');print(json.dumps(meta,indent=2))
if __name__=='__main__':main()
