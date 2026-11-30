"""Isolated academic-demo models; lazy loading preserves the baseline path."""
import json,threading
from pathlib import Path
import numpy as np
from flask import Blueprint,jsonify,request
from app.utils.presentation import PRESENTATION_WORDS
from app.ml.holistic_features import sequence_features,VERSION

upgrade_bp=Blueprint('upgrade',__name__,url_prefix='/api')
ROOT=Path(__file__).resolve().parents[3]
MODEL=ROOT/'ml_pipeline/models/holistic_upgrade'
TOP10=['AGAIN','BAD','BATHROOM','BEAUTIFUL','BIG','BIRD','BLACK','BLUE','BOOK','BORED']
_model=None
_top10_model=None
_lock=threading.Lock()

@upgrade_bp.get('/upgrade_status')
def status():
    ready=(MODEL/'model.keras').exists() and (MODEL/'metadata.json').exists()
    meta=json.loads((MODEL/'metadata.json').read_text()) if ready else {}
    top_meta=json.loads((MODEL/'top10_metadata.json').read_text()) if (MODEL/'top10_metadata.json').exists() else {}
    return jsonify(holistic_ready=ready,version=VERSION,labels=meta.get('labels',[]),
                   threshold=meta.get('threshold',.65),top10_threshold=top_meta.get('threshold',meta.get('top10_threshold',meta.get('threshold',.65))),top10=PRESENTATION_WORDS,
                   validation_accuracy=meta.get('validation_accuracy'))

@upgrade_bp.post('/predict_holistic')
def predict():
    global _model,_top10_model
    if not (MODEL/'metadata.json').exists():return jsonify(error='Holistic model is not ready'),503
    data=request.get_json(silent=True) or {}
    if not isinstance(data,dict):return jsonify(error='Expected an object'),400
    try:
        x=sequence_features(data.get('frames',[]))
        if x[:,139:141].sum()<5 or not x[-1,139:141].any():return jsonify(label=None,confidence=0)
        mode=data.get('mode','TOP10')
        default_meta=MODEL/('top10_metadata.json' if mode=='TOP10' and (MODEL/'top10_metadata.json').exists() else 'metadata.json')
        threshold=float(data.get('threshold',json.loads(default_meta.read_text())['threshold']))
        if not np.isfinite(threshold) or not 0<=threshold<=1:raise ValueError('Invalid confidence')
        mode=data.get('mode','TOP10')
        if mode not in ('TOP10','ALL'):raise ValueError('Invalid vocabulary mode')
    except (ValueError,TypeError,KeyError):return jsonify(error='Invalid holistic sequence or settings'),400
    dedicated=mode=='TOP10' and (MODEL/'top10_metadata.json').exists() and (MODEL/'top10.keras').exists()
    with _lock:
        if _model is None:
            import tensorflow as tf
            _model=tf.keras.models.load_model(MODEL/'model.keras',compile=False)
        if dedicated:
            if _top10_model is None:
                import tensorflow as tf
                _top10_model=tf.keras.models.load_model(MODEL/'top10.keras',compile=False)
            p=np.asarray(_top10_model(x[None],training=False))[0]
        else:p=np.asarray(_model(x[None],training=False))[0]
    meta=json.loads((MODEL/('top10_metadata.json' if dedicated else 'metadata.json')).read_text());index=int(p.argmax());label=meta['labels'][index];confidence=float(p[index])
    candidate=label
    reason='accepted'
    if label not in PRESENTATION_WORDS:reason='outside_vocabulary'
    elif confidence<threshold:reason='low_confidence'
    if reason!='accepted':label=None
    # Diagnostic candidates never bypass the acceptance gate.
    candidates=[{'label':meta['labels'][int(i)],'confidence':float(p[i])}
                for i in np.argsort(p)[-3:][::-1]]
    return jsonify(label=label,confidence=confidence,version=VERSION,
                   candidate=candidate,candidates=candidates,reason=reason,threshold=threshold)
