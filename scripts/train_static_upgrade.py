"""Extract ASL-HG training images; train separate static category forests.

Validation is an image-group split, NOT signer-independent (source lacks IDs).
The supplied test parquet is never loaded. J/Z remain motion-only.
"""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','3')
import sys,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import cv2,numpy as np
from app.ml.static_features import features,VERSION

OUT=ROOT/'ml_pipeline/models/static_upgrade';OUT.mkdir(parents=True,exist_ok=True)
def main():
    cache=OUT/'world_features.npz'
    if not cache.exists():
        import pyarrow.parquet as pq
        import mediapipe as mp
        from mediapipe.tasks.python import vision,BaseOptions
        table=pq.read_table(ROOT/'ml_pipeline/datasets/external/asl_hg/train.parquet')
        meta=json.loads(table.schema.metadata[b'huggingface'])
        labels=meta['info']['features']['label']['names']
        options=vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(ROOT/'app/ml/hand_landmarker.task')),
            running_mode=vision.RunningMode.IMAGE,num_hands=2,min_hand_detection_confidence=.6,min_hand_presence_confidence=.5)
        X=[];y=[];groups=[];seen={};fail={};contradictions=set()
        with vision.HandLandmarker.create_from_options(options) as detector:
            for i,row in enumerate(table.to_pylist()):
                label=labels[row['label']]
                if label in ('J','Z'):continue
                image=cv2.imdecode(np.frombuffer(row['image']['bytes'],np.uint8),cv2.IMREAD_COLOR)
                if image is None:continue
                digest=hashlib.sha256(image.tobytes()).hexdigest()
                if digest in seen:
                    if seen[digest]!=label:contradictions.add(digest)
                    continue
                seen[digest]=label
                result=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)))
                if not result.hand_landmarks:
                    fail[label]=fail.get(label,0)+1;continue
                # Deterministic largest palm; same choice as live static recognition.
                hands=[np.array([[p.x,p.y,p.z] for p in hand]) for hand in result.hand_world_landmarks]
                if not hands:continue
                k=max(range(len(hands)),key=lambda j:np.linalg.norm(hands[j][9]-hands[j][0]))
                X.append(features(hands[k],result.handedness[k][0].category_name));y.append(label);groups.append(digest)
                if i%1000==0:print('extract',i,'accepted',len(X),flush=True)
        keep=[i for i,g in enumerate(groups) if g not in contradictions]
        np.savez_compressed(cache,X=np.array(X)[keep],y=np.array(y)[keep],groups=np.array(groups)[keep])
        (OUT/'extraction.json').write_text(json.dumps({'failures':fail,'contradictory_images':len(contradictions),'rows':len(keep)},indent=2))
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report,accuracy_score
    data=np.load(cache);models={};reports={};parity=[]
    for mode,allowed in [('LETTERS',list('ABCDEFGHIKLMNOPQRSTUVWXY')),('NUMBERS',list('0123456789'))]:
        mask=np.isin(data['y'],allowed);X=data['X'][mask];y=data['y'][mask]
        if set(y)!=set(allowed):raise ValueError(f'Missing classes: {set(allowed)-set(y)}')
        tr,va=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=42)
        clf=RandomForestClassifier(n_estimators=96,max_depth=20,max_leaf_nodes=256,min_samples_leaf=2,class_weight='balanced',n_jobs=-1,random_state=42)
        # Encode explicitly: numeric-looking string labels can be coerced by
        # sklearn's balanced-weight path and fail to match the original classes.
        label_names=np.array(sorted(set(y)))
        encoded=np.searchsorted(label_names,y)
        clf.fit(X[tr],encoded[tr]);prob=clf.predict_proba(X[va]);pred=label_names[clf.classes_[prob.argmax(1)]];conf=prob.max(1)
        sweep=[]
        for threshold in [.5,.55,.6,.65,.7,.75,.8,.85,.9]:
            accepted=conf>=threshold;n=int(accepted.sum());correct=int((pred[accepted]==y[va][accepted]).sum())
            sweep.append(dict(threshold=threshold,accepted=n,correct=correct,coverage=n/len(va),precision=correct/n if n else 0))
        eligible=[s for s in sweep if s['coverage']>=.5]
        selected=max(eligible or sweep,key=lambda s:(s['precision'],s['coverage']))
        trees=[]
        for estimator in clf.estimators_:
            t=estimator.tree_;values=t.value[:,0,:];values=values/np.maximum(values.sum(1,keepdims=True),1e-12)
            trees.append(dict(left=t.children_left.tolist(),right=t.children_right.tolist(),feature=t.feature.tolist(),threshold=t.threshold.tolist(),value=[np.round(v,8).tolist() if t.children_left[i]==-1 else [] for i,v in enumerate(values)]))
        models[mode]=dict(labels=label_names[clf.classes_].tolist(),threshold=selected['threshold'],trees=trees)
        parity.extend(dict(mode=mode,features=X[va[i]].tolist(),label=str(pred[i]),confidence=float(conf[i])) for i in range(min(50,len(va))))
        reports[mode]=dict(accuracy=accuracy_score(y[va],pred),selected=selected,sweep=sweep,train=len(tr),validation=len(va),
                          classification_report=classification_report(y[va],pred,output_dict=True,zero_division=0))
        print(mode,reports[mode]['accuracy'],selected,flush=True)
    artifact={'version':VERSION,'models':models,'source':'ASL-HG / DOI 10.17632/j4y5w2c8w9.1; CC BY 4.0',
              'limitations':'Image-disjoint validation, unknown signer overlap; 0 uses a two-hand source variant; not live accuracy.'}
    (OUT/'model.json').write_text(json.dumps(artifact,separators=(',',':')))
    (OUT/'validation.json').write_text(json.dumps(reports,indent=2))
    (OUT/'parity.json').write_text(json.dumps(parity))
    target=ROOT/'frontend/models';target.mkdir(exist_ok=True)
    (target/'static_classifier.json').write_bytes((OUT/'model.json').read_bytes())

if __name__=='__main__':main()
