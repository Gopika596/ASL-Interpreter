"""Re-extract local WLASL train/val source videos; never read test video pixels."""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','3')
import sys,json,csv,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import cv2,numpy as np
from app.ml.holistic_features import sequence_features,VERSION
OUT=ROOT/'ml_pipeline/models/holistic_upgrade';OUT.mkdir(parents=True,exist_ok=True)
ARCHIVE=Path('C:/Users/ASUS/Downloads/archive/videos')

def main():
    rows=list(csv.DictReader((ROOT/'ml_pipeline/datasets/external/wlasl_100/reports/wlasl_100_class_mapping.csv').open()))
    # Reserve every original test signer too; no test-derived optimization.
    test_signers={r['signer_id'] for r in rows if r['split']=='test'}
    val_signers={r['signer_id'] for r in rows if r['split']=='val'}-test_signers
    # Official WLASL splits share signers. Preserve original test videos and use
    # original train/val only; report overlap rather than invent a split guarantee.
    cache=OUT/'features.npz'
    if not cache.exists():
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions,vision
        X=[];y=[];splits=[];signers=[];ids=[];seen={};fail=[]
        for n,r in enumerate(rows):
            if r['split']=='test':continue
            path=ARCHIVE/(r['video_id']+'.mp4')
            if not path.exists():continue
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in seen:continue
            seen[digest]=r['label']
            hp=vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(ROOT/'app/ml/hand_landmarker.task')),running_mode=vision.RunningMode.VIDEO,num_hands=2,min_hand_detection_confidence=.6,min_hand_presence_confidence=.5,min_tracking_confidence=.5)
            pp=vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(ROOT/'app/ml/pose_landmarker.task')),running_mode=vision.RunningMode.VIDEO,min_pose_detection_confidence=.5,min_pose_presence_confidence=.5,min_tracking_confidence=.5)
            frames=[];cap=cv2.VideoCapture(str(path));fps=cap.get(cv2.CAP_PROP_FPS) or 25
            aspect=cap.get(cv2.CAP_PROP_FRAME_WIDTH)/max(1,cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            raw_dir=OUT/'raw_frames';raw_dir.mkdir(exist_ok=True)
            raw_path=raw_dir/(r['video_id']+'.json')
            # The feature contract consumes the trailing two seconds only.
            # Seek there before extraction instead of processing discarded pixels.
            index=max(0,int(cap.get(cv2.CAP_PROP_FRAME_COUNT)-2.1*fps));cap.set(cv2.CAP_PROP_POS_FRAMES,index)
            if raw_path.exists():frames=json.loads(raw_path.read_text())
            else:
                with vision.HandLandmarker.create_from_options(hp) as hand,vision.PoseLandmarker.create_from_options(pp) as pose:
                    while True:
                        ok,bgr=cap.read()
                        if not ok:break
                        index+=1
                        if index%max(1,round(fps/15))!=0:continue
                        ts=round(index*1000/fps);image=mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
                        h=hand.detect_for_video(image,ts);p=pose.detect_for_video(image,ts);frame={'ts':ts}
                        for k,lm in enumerate(h.hand_landmarks):frame[h.handedness[k][0].category_name.lower()]=[[q.x,q.y,q.z] for q in lm]
                        if p.pose_landmarks:
                            ps=p.pose_landmarks[0]
                            if min(ps[i].visibility for i in [0,11,12])>=.5:frame['pose']=[[ps[i].x,ps[i].y,ps[i].z] for i in [0,11,12]]
                        frames.append(frame)
            cap.release()
            for frame in frames:frame['aspect']=aspect
            raw_path.write_text(json.dumps(frames))
            if len(frames)<5:fail.append(r['video_id']);continue
            x=sequence_features(frames[-300:])
            if x[:,139:141].sum()<5:fail.append(r['video_id']);continue
            X.append(x);y.append(r['label']);splits.append(r['split']);signers.append(r['signer_id']);ids.append(r['video_id'])
            if len(X)%20==0:print('holistic extracted',len(X),'row',n,flush=True)
        np.savez_compressed(cache,X=X,y=y,split=splits,signer=signers,ids=ids)
        (OUT/'extraction.json').write_text(json.dumps({'failures':fail,'videos':len(X)},indent=2))
    data=np.load(cache);labels=sorted(set(data['y'][data['split']=='train']))
    train=data['split']=='train';val=(data['split']=='val')&np.isin(data['y'],labels)
    if not val.any():raise ValueError('No validation support')
    X=data['X'][train];V=data['X'][val];y=np.array([labels.index(l) for l in data['y'][train]]);vy=np.array([labels.index(l) for l in data['y'][val]])
    import tensorflow as tf
    from sklearn.metrics import classification_report
    tf.keras.utils.set_random_seed(42)
    model=tf.keras.Sequential([tf.keras.layers.Input((30,146)),tf.keras.layers.LayerNormalization(),tf.keras.layers.GRU(96),tf.keras.layers.Dropout(.4),tf.keras.layers.Dense(len(labels),activation='softmax')])
    model.compile(optimizer=tf.keras.optimizers.Adam(.001),loss='sparse_categorical_crossentropy',metrics=['accuracy'])
    counts=np.bincount(y);weights={i:float(len(y)/(len(labels)*n)) for i,n in enumerate(counts)}
    history=model.fit(X,y,validation_data=(V,vy),class_weight=weights,batch_size=32,epochs=80,verbose=2,callbacks=[tf.keras.callbacks.EarlyStopping(patience=12,restore_best_weights=True),tf.keras.callbacks.ReduceLROnPlateau(patience=5,factor=.5)])
    model.save(OUT/'model.keras');prob=model.predict(V,verbose=0);pred=prob.argmax(1);conf=prob.max(1)
    sweep=[]
    for t in [.5,.55,.6,.65,.7,.75,.8,.85,.9]:
        a=conf>=t;n=int(a.sum());c=int((pred[a]==vy[a]).sum());sweep.append(dict(threshold=t,accepted=n,correct=c,precision=c/n if n else 0,coverage=n/len(vy)))
    usable=[s for s in sweep if s['coverage']>=.2];selected=max(usable or sweep,key=lambda s:(s['precision'],s['coverage']))
    report=dict(version=VERSION,labels=labels,threshold=selected['threshold'],validation_accuracy=float((pred==vy).mean()),top5=float(np.mean([v in np.argsort(p)[-5:] for v,p in zip(vy,prob)])),selected=selected,sweep=sweep,
      per_class=classification_report(vy,pred,labels=list(range(len(labels))),target_names=labels,output_dict=True,zero_division=0),
      signer_overlap=sorted(set(data['signer'][train])&set(data['signer'][val])),missing_training_classes=sorted(set(r['label'] for r in rows)-set(labels)),history=history.history,
      limitations=['Original WLASL train/val split; signer overlap reported. Test not evaluated. Isolated clips do not prove live accuracy.'])
    (OUT/'metadata.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:report[k] for k in ['validation_accuracy','top5','selected','missing_training_classes']},indent=2))

if __name__=='__main__':main()
