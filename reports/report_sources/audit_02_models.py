"""Audit 2: load every saved model artifact, extract hyperparameters, verify identity."""
import joblib, json, hashlib, numpy as np, pandas as pd
from pathlib import Path
M = Path('models'); OUT = Path('reports/evidence')
def md5(p):
    h=hashlib.md5()
    with open(p,'rb') as f:
        for c in iter(lambda: f.read(1<<20), b''): h.update(c)
    return h.hexdigest()

rep={}
models={}
for f in sorted(M.glob('*.joblib')):
    m = joblib.load(f)
    info={'file': f.name, 'size_bytes': f.stat().st_size, 'md5': md5(f),
          'class': type(m).__module__+'.'+type(m).__name__}
    try:
        params = m.get_params()
        info['params'] = {k: (str(v) if not isinstance(v,(int,float,str,bool,type(None))) else v)
                          for k,v in params.items()}
    except Exception as e:
        info['params_error']=str(e)
    for attr in ['n_features_in_','feature_name_','classes_','n_estimators','n_iter_','best_iteration_','tree_count_']:
        if hasattr(m, attr):
            v=getattr(m,attr)
            if attr=='feature_name_': info['feature_name_head']=list(v)[:5]; info['n_feature_name_']=len(v)
            elif isinstance(v,np.ndarray): info[attr]=v.tolist() if v.size<10 else f'array shape {v.shape}'
            else: info[attr]=v if isinstance(v,(int,float,str)) else str(v)
    rep[f.stem]=info
    models[f.stem]=m
    print(f"\n=== {f.name} === {info['class']}  md5={info['md5'][:12]} size={info['size_bytes']:,}")

# identity: is best_model == lightgbm?
print('\nbest_model md5 == lightgbm md5 ?', rep['best_model']['md5']==rep['lightgbm']['md5'])
rep['_best_model_equals_lightgbm'] = rep['best_model']['md5']==rep['lightgbm']['md5']

json.dump(rep, open(OUT/'model_artifacts.json','w'), indent=2, default=str)

# --- hyperparameter table (non-default / key params)
rows=[]
for name,info in rep.items():
    if name.startswith('_'): continue
    p=info.get('params',{})
    rows.append({'artifact':name,'class':info['class'].split('.')[-1],
                 'size_kb':round(info['size_bytes']/1024,1),
                 'n_features_in_':info.get('n_features_in_',''),
                 'key_params': json.dumps({k:v for k,v in p.items() if k in
                    ['n_estimators','iterations','max_depth','depth','learning_rate','num_leaves',
                     'min_samples_split','min_samples_leaf','min_child_samples','subsample','colsample_bytree',
                     'class_weight','auto_class_weights','scale_pos_weight','solver','max_iter','random_state',
                     'random_seed','n_jobs','C','penalty','criterion','bootstrap','verbose']}, default=str)})
pd.DataFrame(rows).to_csv(Path('reports/tables')/'model_hyperparameters.csv', index=False)
for r in rows: print(r['artifact'], '->', r['key_params'][:400])
