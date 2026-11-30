"""Evaluate the requested ten words on validation only, without top-ten renormalization."""
import sys
import json
import hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from app.ml.preprocessing import normalize_sequence
from app.core.config import WORD_CONF_THRESHOLD

WORDS=['AGAIN','BAD','BATHROOM','BEAUTIFUL','BIG','BIRD','BLACK','BLUE','BOOK','BORED']


def main():
    import tensorflow as tf
    model_path=ROOT/'ml_pipeline/models/final100/word_model.keras'
    digest=hashlib.sha256(model_path.read_bytes()).hexdigest()
    labels=json.loads((model_path.parent/'word_labels.json').read_text())
    files=sorted(p for p in (ROOT/'ml_pipeline/datasets/processed/msasl100/val').rglob('*.npy') if p.parent.name in WORDS)
    if not files: raise RuntimeError('No target-word validation samples available.')
    X=np.stack([normalize_sequence(np.load(p,allow_pickle=False)) for p in files])
    if X.shape[1:]!=(30,63) or not np.isfinite(X).all(): raise ValueError('Invalid validation feature contract')
    model=tf.keras.models.load_model(model_path,compile=False)
    scores=model.predict(X,verbose=0)
    rows=[]
    for p,prob in zip(files,scores):
        index=int(prob.argmax()); confidence=float(prob[index])
        rows.append(dict(sample=p.stem,expected=p.parent.name,predicted=labels[index],
                         confidence=confidence,accepted=confidence+1e-7>=WORD_CONF_THRESHOLD,
                         top5_correct=p.parent.name in [labels[int(i)] for i in np.argsort(prob)[-5:]]))
    counts={}
    for word in WORDS:
        group=[r for r in rows if r['expected']==word]; n=len(group)
        accepted=[r for r in group if r['accepted']]
        correct=sum(r['predicted']==word for r in group)
        shown=sum(r['predicted']==word for r in accepted)
        tp=sum(r['expected']==word and r['predicted']==word for r in rows)
        fp=sum(r['expected']!=word and r['predicted']==word for r in rows)
        fn=n-tp
        counts[word]=dict(support=n,correct=correct,accuracy=correct/n if n else None,
            accepted=len(accepted),correct_displayed=shown,incorrect_displayed=len(accepted)-shown,
            f1=2*tp/(2*tp+fp+fn) if n and 2*tp+fp+fn else None)
    accepted=[r for r in rows if r['accepted']]
    output=dict(split='validation only',threshold=WORD_CONF_THRESHOLD,model_sha256=digest,
        samples=len(rows),raw_accuracy=sum(r['predicted']==r['expected'] for r in rows)/len(rows),
        top5_accuracy=sum(r['top5_correct'] for r in rows)/len(rows),
        coverage=len(accepted)/len(rows),displayed_precision=sum(r['predicted']==r['expected'] for r in accepted)/len(accepted) if accepted else None,
        per_class=counts,rows=rows,
        limitations=['No unseen-word negatives in this subset; per-class precision/F1 are conditional on these target inputs.',
                    'Missing validation classes are unmeasurable, not zero accuracy.',
                    'Recorded isolated samples do not establish live camera accuracy.'])
    assert digest==hashlib.sha256(model_path.read_bytes()).hexdigest()
    out=ROOT/'results/target10_validation_2026-11-17.json'
    out.write_text(json.dumps(output,indent=2))
    print(json.dumps({k:v for k,v in output.items() if k!='rows'},indent=2))


if __name__=='__main__': main()
