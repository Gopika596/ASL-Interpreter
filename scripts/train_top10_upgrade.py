"""Fine-tune a separate Top-10 + OTHER head using train/validation only."""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','3')
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report
OUT=Path(__file__).resolve().parents[1]/'ml_pipeline/models/holistic_upgrade'
labels=['AGAIN','BAD','BATHROOM','BEAUTIFUL','BIG','BIRD','BLACK','BLUE','BOOK','BORED','OTHER']
tf.keras.utils.set_random_seed(42)
data=np.load(OUT/'features.npz');tr=data['split']=='train';va=data['split']=='val'
y=np.array([labels.index(l) if l in labels else 10 for l in data['y']])
if set(y[tr])!=set(range(11)):raise ValueError('All ten training words and negative examples are required')
base=tf.keras.models.load_model(OUT/'model.keras',compile=False)
encoder=tf.keras.Model(base.inputs,base.layers[-3].output)
encoder.trainable=False
inputs=tf.keras.layers.Input((30,146));x=encoder(inputs,training=False)
x=tf.keras.layers.Dropout(.3)(x);outputs=tf.keras.layers.Dense(11,activation='softmax')(x)
model=tf.keras.Model(inputs,outputs);model.compile(optimizer=tf.keras.optimizers.Adam(.003),loss='sparse_categorical_crossentropy',metrics=['accuracy'])
counts=np.bincount(y[tr],minlength=11);weights={i:float(tr.sum()/(11*n)) for i,n in enumerate(counts)}
history=model.fit(data['X'][tr],y[tr],validation_data=(data['X'][va],y[va]),class_weight=weights,batch_size=32,epochs=80,verbose=2,
                  callbacks=[tf.keras.callbacks.EarlyStopping(patience=12,restore_best_weights=True),tf.keras.callbacks.ReduceLROnPlateau(patience=5,factor=.5)])
model.save(OUT/'top10.keras');p=model.predict(data['X'][va],verbose=0);pred=p.argmax(1);conf=p.max(1);target=y[va]!=10
sweep=[]
for t in [.05,.1,.15,.2,.25,.3,.35,.4,.45,.5,.55,.6,.65,.7,.75,.8,.85,.9]:
    accepted=(conf>=t)&(pred!=10);n=int(accepted.sum());c=int((accepted&(pred==y[va])).sum())
    sweep.append(dict(threshold=t,accepted=n,correct=c,incorrect=n-c,precision=c/n if n else 0,coverage=float(accepted.mean()),target_coverage=float((accepted&target).sum()/max(1,target.sum()))))
usable=[s for s in sweep if s['target_coverage']>=.2];selected=max(usable or sweep,key=lambda s:(s['precision'],s['target_coverage']))
report=dict(labels=labels,threshold=selected['threshold'],selected=selected,coverage_requirement_met=bool(usable),sweep=sweep,
            target_support=int(target.sum()),target_accuracy=float((pred[target]==y[va][target]).mean()),
            per_class=classification_report(y[va],pred,labels=list(range(11)),target_names=labels,output_dict=True,zero_division=0),history=history.history)
(OUT/'top10_metadata.json').write_text(json.dumps(report,indent=2))
print(json.dumps({k:report[k] for k in ['threshold','selected','target_support','target_accuracy']},indent=2))
