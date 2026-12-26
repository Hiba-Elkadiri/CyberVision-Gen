"""Generate and validate a small diagnostic sample from the saved A v5 checkpoint."""
from __future__ import annotations
import hashlib,json,sys,time
from pathlib import Path
import numpy as np,pandas as pd,torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.models.conditional_wgan_gp_hybrid_v5 import HybridGeneratorV5
from src.representations.hybrid_prototypes_61d import SignedAsinhTransform,BINARY_FLAGS,TRIPLETS
from src.evaluation.constraint_validator_v2 import validate_frame_v2
from src.evaluation.validate_hybrid_v3_samples import exact_training_duplicate_scan
from src.training.train_hybrid_v3 import available_ram_gib,file_sha256

def main():
 out=ROOT/'results/experiments/hybrid_v5_a_diagnostic'
 if out.exists():raise FileExistsError(f'Refusing existing output directory: {out}')
 ram=available_ram_gib()
 if ram<1.0:raise MemoryError(f'RAM guard: only {ram:.2f} GiB available')
 ck=ROOT/'models/experiments/hybrid_v5_a_smoke/a_hybrid_v5_smoke.pt'; cksha=file_sha256(ck)
 state=torch.load(ck,map_location='cpu',weights_only=True);cfg=state['config']; names=state['feature_names'];classes=state['classes']
 if len(classes)!=12 or len(names)!=61:raise ValueError('Unexpected checkpoint class/feature dimensions')
 if state['training_source']!='train_fit only' or state['test_csv_read'] or state['train_monitor_used']:raise ValueError('Checkpoint provenance guard failed')
 tr=SignedAsinhTransform(tuple(state['asinh_feature_names']),np.asarray(state['asinh_scales'],dtype=np.float64))
 g=HybridGeneratorV5(int(cfg['latent_dim']),classes,names,tr,state['integer_features'],int(cfg['embedding_dim']),int(cfg['hidden_dim']));g.load_state_dict(state['generator_state_dict']);g.eval()
 seed=20261221;rows=[];labels=[];class_ids=[];start=time.perf_counter();torch.set_num_threads(1)
 with torch.no_grad():
  for i,label in enumerate(classes):
   rng=torch.Generator(device='cpu').manual_seed(seed+i);z=torch.randn(5,int(cfg['latent_dim']),generator=rng);y=torch.full((5,),i,dtype=torch.long);v=g.native_output(z,y)
   if v.shape!=(5,61) or not torch.isfinite(v).all():raise FloatingPointError(f'Invalid output dimensions/values for {label!r}')
   rows.append(v.numpy());labels.extend([label]*5);class_ids.extend([i]*5)
 values=np.concatenate(rows);frame=pd.DataFrame(values,columns=names);frame['Label']=labels
 if len(frame)!=60 or frame.Label.value_counts().to_dict()!={c:5 for c in classes}:raise ValueError('Class-label association/count check failed')
 if not set(np.unique(frame[list(BINARY_FLAGS)].to_numpy())).issubset({0.,1.}):raise ValueError('Non-binary E2 output')
 for trip in TRIPLETS.values():
  if not ((frame[trip[0]]<=frame[trip[1]])&(frame[trip[1]]<=frame[trip[2]])).all():raise ValueError(f'E5 order failure: {trip}')
 schema=json.loads((ROOT/'configs/plausibility_constraints_v2_2_proposed.json').read_text(encoding='utf-8'));vr=validate_frame_v2(frame,schema)
 feature_records=[]
 for _,r in vr.records[vr.records.group.eq('__all__')].iterrows():feature_records.append(r.to_dict())
 class_rows=[]
 for label,group in frame.groupby('Label',sort=False):
  res=validate_frame_v2(group,schema);rr=res.records[res.records.group.eq('__all__')]
  class_rows.append({'class':label,'rows':len(group),'invalid_rows':res.invalid_rows,'invalid_rate':res.invalid_rate,'nonfinite':int((~np.isfinite(group[names].to_numpy(float))).sum()),'integer_violations':int(rr[rr.rule_type.eq('integer')].violation_count.sum()),'binary_violations':int(sum((~group[f].isin([0.,1.])).sum() for f in BINARY_FLAGS)),'order_violations':int(rr[rr.rule_type.eq('ordered_min_mean_max')].violation_count.sum())})
 by_rule=vr.records[vr.records.group.eq('__all__')].groupby(['rule_type','hard_constraint'],as_index=False).agg(violations=('violation_count','sum'),rule_instances=('variable_or_relation','count'))
 means=np.asarray([state['config'].get('unused',0) for _ in names]) if False else None
 params=json.loads((ROOT/'data/splits/model_b_v2_preprocessing_parameters.json').read_text(encoding='utf-8'));mean=np.asarray([params['scaler_mean'][f] for f in names]);scale=np.asarray([params['scaler_scale'][f] for f in names])
 dup=exact_training_duplicate_scan(ROOT/'data/processed/model_b_v2/train_fit.csv',frame,names,mean,scale,chunksize=5000)
 if available_ram_gib()<0.9:raise MemoryError('RAM safety stop after duplicate scan')
 # descriptive train_fit range reference comes from the existing exact audit, no new fitting
 audit=pd.read_csv(ROOT/'results/tables/feature_support_exact_61d.csv');audit=audit[audit.source.eq('train_fit')].set_index('feature')
 dist=[]
 for f in names:
  x=frame[f].to_numpy(float);a=audit.loc[f];dist.append({'feature':f,'generated_min':x.min(),'generated_median':np.median(x),'generated_max':x.max(),'train_fit_min':a['min'],'train_fit_median':a['median'],'train_fit_max':a['max'],'outside_train_fit_range':int(((x<a['min'])|(x>a['max'])).sum()),'range_is_hard_rule':False})
 if file_sha256(ck)!=cksha:raise RuntimeError('v5 checkpoint hash changed during generation')
 out.mkdir(parents=True,exist_ok=False);frame.to_csv(out/'a_v5_native_with_labels.csv',index=False,float_format='%.17g');frame[names].to_csv(out/'a_v5_native_features.csv',index=False,float_format='%.17g')
 pd.DataFrame(feature_records).to_csv(out/'validator_details.csv',index=False);pd.DataFrame(class_rows).to_csv(out/'validation_by_class.csv',index=False);by_rule.to_csv(out/'validation_by_rule.csv',index=False);pd.DataFrame(dist).to_csv(out/'distribution_ranges_trainfit_descriptive.csv',index=False)
 (out/'duplicates.json').write_text(json.dumps({'internal_duplicate_rows':int(frame.duplicated(subset=names,keep=False).sum()),'exact_train_fit_duplicates':int(sum(dup.values())),'train_fit_rows_scanned_for_exact_duplicates':True},indent=2)+'\n',encoding='utf-8')
 meta={'checkpoint':str(ck.relative_to(ROOT)),'checkpoint_sha256':cksha,'experiment_id':state['experiment_id'],'architecture':'HybridGeneratorV5 conditional MLP; E1/E2/E5','generation_seed':seed,'training_seed':cfg['seed'],'classes':classes,'per_class':5,'rows':len(frame),'feature_count':61,'class_id_map':{str(i):c for i,c in enumerate(classes)},'ram_before_gib':ram,'ram_after_gib':available_ram_gib(),'generation_seconds':time.perf_counter()-start,'invalid_rows':vr.invalid_rows,'invalid_rate':vr.invalid_rate,'post_generation_repair':False,'test_csv_read':False,'train_monitor_used':False}
 (out/'metadata.json').write_text(json.dumps(meta,indent=2,ensure_ascii=True)+'\n',encoding='utf-8');(out/'execution.log').write_text(json.dumps(meta,indent=2,ensure_ascii=True)+'\n',encoding='utf-8')
 print(json.dumps(meta,indent=2,ensure_ascii=True))
if __name__=='__main__':main()
