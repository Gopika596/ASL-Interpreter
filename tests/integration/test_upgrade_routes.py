import json
import numpy as np
import pytest
from flask import Flask
from app.api.routes import upgrade

@pytest.fixture
def client(tmp_path,monkeypatch):
    (tmp_path/'metadata.json').write_text(json.dumps({'labels':['BOOK','OTHER'],'threshold':.6}))
    monkeypatch.setattr(upgrade,'MODEL',tmp_path)
    monkeypatch.setattr(upgrade,'_model',lambda x,training:np.array([[.8,.2]]))
    app=Flask(__name__);app.register_blueprint(upgrade.upgrade_bp)
    return app.test_client()

def payload():
    p=np.zeros((21,3));p[:,0]=.3;p[:,1]=.4;p[9,1]=.5
    return {'frames':[{'ts':i*100,'left':p.tolist()} for i in range(21)]}

def test_prediction_and_confidence(client):
    body=payload()
    assert client.post('/api/predict_holistic',json=body).json['label']=='BOOK'
    body['threshold']=.9
    assert client.post('/api/predict_holistic',json=body).json['label'] is None

def test_no_hand_and_malformed_input(client):
    assert client.post('/api/predict_holistic',json={'frames':[{'ts':0},{'ts':2000}]}).json['label'] is None
    assert client.post('/api/predict_holistic',json={'frames':[None,None]}).status_code==400
    body=payload();body['threshold']=2
    assert client.post('/api/predict_holistic',json=body).status_code==400

def test_top10_is_rejection_not_renormalization(client,monkeypatch):
    monkeypatch.setattr(upgrade,'_model',lambda x,training:np.array([[.2,.8]]))
    body=payload()
    assert client.post('/api/predict_holistic',json=body).json['label'] is None
    body['mode']='ALL'
    assert client.post('/api/predict_holistic',json=body).json['label'] is None


def test_rejected_diagnostics_do_not_accept(client):
    body=payload();body['threshold']=.9
    result=client.post('/api/predict_holistic',json=body).json
    assert result['label'] is None
    assert result['candidate']=='BOOK'
    assert result['reason']=='low_confidence'
    assert result['candidates'][0]=={'label':'BOOK','confidence':.8}


def test_removed_winner_is_rejected_not_remapped(client,monkeypatch):
    (upgrade.MODEL/'metadata.json').write_text(json.dumps({'labels':['BIRD','BOOK'],'threshold':.6}))
    result=client.post('/api/predict_holistic',json=payload()).json
    assert result['label'] is None
    assert result['candidate']=='BIRD'
    assert result['reason']=='outside_vocabulary'
