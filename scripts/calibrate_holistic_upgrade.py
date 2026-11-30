"""Validation-only mode calibration with out-of-vocabulary negatives included."""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','3')
import json,hashlib
from pathlib import Path
import numpy as np
import tensorflow as tf
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'ml_pipeline/models/holistic_upgrade'
TOP10=['AGAIN','BAD','BATHROOM','BEAUTIFUL','BIG','BIRD','BLACK','BLUE','BOOK','BORED']
meta=json.loads((OUT/'metadata.json').read_text());data=np.load(OUT/'features.npz');mask=data['split']=='val'
X=data['X'][mask];truth=data['y'][mask];labels=np.array(meta['labels'])
model=tf.keras.models.load_model(OUT/'model.keras',compile=False);prob=model.predict(X,verbose=0);pred=labels[prob.argmax(1)];conf=prob.max(1)
results={}
for mode,allowed in [('ALL',meta['labels']),('TOP10',TOP10)]:
    target=np.isin(truth,allowed);sweep=[]
    for threshold in [.05,.1,.15,.2,.25,.3,.35,.4,.45,.5,.55,.6,.65,.7,.75,.8,.85,.9]:
        accepted=(conf>=threshold)&np.isin(pred,allowed)
        correct=int(np.sum(accepted&(pred==truth)));n=int(accepted.sum())
        sweep.append(dict(threshold=threshold,accepted=n,correct=correct,incorrect=n-correct,
                          precision=correct/n if n else 0,coverage=float(accepted.mean()),
                          target_coverage=float((accepted&target).sum()/max(1,target.sum()))))
    usable=[s for s in sweep if s['target_coverage']>=.2]
    best=max(usable or sweep,key=lambda s:(s['precision'],s['target_coverage']))
    results[mode]={'selected':best,'coverage_requirement_met':bool(usable),'sweep':sweep,'target_support':int(target.sum()),
                   'raw_accuracy':float((pred[target]==truth[target]).mean()) if target.any() else None}
meta['mode_calibration']=results;meta['threshold']=results['ALL']['selected']['threshold']
meta['top10_threshold']=results['TOP10']['selected']['threshold']
meta['top10_per_class']={w:{'support':int((truth==w).sum()),'raw_correct':int(((truth==w)&(pred==w)).sum())} for w in TOP10}
meta['model_sha256']=hashlib.sha256((OUT/'model.keras').read_bytes()).hexdigest()
meta['source']='WLASL source videos in local archive, academic demo scope; original train/val split'
(OUT/'metadata.json').write_text(json.dumps(meta,indent=2))
(OUT/'validation_predictions.json').write_text(json.dumps([{'id':str(i),'truth':str(t),'predicted':str(p),'confidence':float(c)} for i,t,p,c in zip(data['ids'][mask],truth,pred,conf)],indent=2))
print(json.dumps(results,indent=2))
