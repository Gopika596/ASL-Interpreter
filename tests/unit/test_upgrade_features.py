import json,subprocess
from pathlib import Path
import numpy as np
import pytest
from app.ml.static_features import features
from app.ml.holistic_features import sequence_features

ROOT=Path(__file__).resolve().parents[2]

def hand():
    p=np.arange(63,dtype=float).reshape(21,3)/100;p[0]=[.2,.3,0];p[9]=[.25,.45,.01]
    return p

def test_browser_python_static_parity():
    p=hand();script="import {handFeatures} from './frontend/js/static_classifier.js';console.log(JSON.stringify(handFeatures("+json.dumps(p.tolist())+",'Left')));"
    output=subprocess.check_output(['node','--experimental-default-type=module','--input-type=module','-e',script],cwd=ROOT,text=True)
    np.testing.assert_allclose(features(p,'Left'),json.loads(output),rtol=1e-6,atol=1e-6)

def test_translation_scale_and_handedness():
    p=hand();q=p.copy();q[:,0]*=-1
    np.testing.assert_allclose(features(p,'Right'),features(q,'Left'),atol=1e-6)
    np.testing.assert_allclose(features(p,'Right'),features(p*2+3,'Right'),atol=1e-5)

def frames():
    p=hand()
    return [dict(ts=i*100,left=(p+[i*.001,0,0]).tolist(),pose=[[.5,.2,0],[.3,.4,0],[.7,.4,0]]) for i in range(21)]

def test_both_hands_location_and_single_hand_velocity():
    x=sequence_features(frames());assert x.shape==(30,146)
    assert x[:,139].all() and not x[:,140].any()
    assert np.any(x[:,142:144])
    f=frames()
    for row in f:row['right']=hand().tolist()
    y=sequence_features(f);assert y[:,140].all();assert np.any(y[:,63:126])

def test_no_hands_and_bad_timestamps():
    assert not sequence_features([{'ts':0},{'ts':2000}])[:,139:141].any()
    with pytest.raises(ValueError):sequence_features([{'ts':0},{'ts':0}])
    with pytest.raises(ValueError):sequence_features([None,None])

def test_absent_pose_does_not_invent_wrist_depth():
    f=frames()
    for row in f:row.pop('pose')
    x=sequence_features(f)
    assert not x[:,126:139].any() and not x[:,141:].any()

def test_video_aspect_correction():
    a=frames();b=json.loads(json.dumps(a))
    for f in b:
        f['aspect']=2
        for key in ('left','pose'):
            for p in f[key]:p[0]/=2;p[2]/=2
    np.testing.assert_allclose(sequence_features(a),sequence_features(b),atol=1e-6)
