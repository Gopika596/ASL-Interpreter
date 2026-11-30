"""Real-model validation-path smoke check; never loads test examples."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
from flask import Flask
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from app.api.routes.upgrade import upgrade_bp
from app.ml.holistic_features import sequence_features

def main():
    folder=ROOT/'ml_pipeline/models/holistic_upgrade'
    data=np.load(folder/'features.npz')
    indices=np.where(data['split']=='val')[0]
    mismatches=[]; inference_frames=None
    for i in indices:
        frames=json.loads((folder/'raw_frames'/f"{data['ids'][i]}.json").read_text())[-300:]
        if not np.allclose(sequence_features(frames),data['X'][i],atol=1e-6):mismatches.append(str(data['ids'][i]))
        x=sequence_features(frames)
        if x[-1,139:141].any() and x[:,139:141].sum()>=5:inference_frames=frames
    assert not mismatches, mismatches
    app=Flask(__name__);app.register_blueprint(upgrade_bp);client=app.test_client()
    results={}
    assert inference_frames is not None
    for mode in ('ALL','TOP10'):
        r=client.post('/api/predict_holistic',json={'frames':inference_frames,'mode':mode})
        assert r.status_code==200, r.get_data(as_text=True)
        assert r.json.get('version')=='holistic146-v2' and r.json['confidence']>0
        results[mode]=r.json
    empty=client.post('/api/predict_holistic',json={'frames':[{'ts':0},{'ts':2000}]})
    assert empty.status_code==200 and empty.json['label'] is None
    assert client.post('/api/predict_holistic',json=[1,2]).status_code==400
    baseline=ROOT/'ml_pipeline/models/final100/word_model.keras'
    digest=hashlib.sha256(baseline.read_bytes()).hexdigest()
    assert digest=='0570e8fff2f2ddb92430d621d303da3e1c0b634d13a5204cc26946025cefde4a'
    report={'validation_windows_matching_live_features':len(indices),'real_model_responses':results,
            'empty_hand_rejected':True,'malformed_request_rejected':True,'baseline_sha256':digest,
            'test_evaluated':False,'webcam_accuracy_measured':False}
    (ROOT/'results/upgrade_verification_2026-11-18.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
