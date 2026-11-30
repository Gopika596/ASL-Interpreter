import json
import numpy as np
import pytest
from scripts.prepare_live_captures import collect


def export(tmp_path, **overrides):
    left = np.zeros((30,21,3), dtype=float)
    left[:,9,0] = .2
    rec = dict(consent=True,rights_confirmed=True,provenance='consented-local-webcam',
               pipeline='browser-ema045-left-first-30-v1',signer='a',session='one',split='train',
               category='WORDS',label='BOOK',windows=[dict(left=left.tolist(),right=np.zeros_like(left).tolist())])
    rec.update(overrides)
    path = tmp_path / f'{len(list(tmp_path.iterdir()))}.json'
    path.write_text(json.dumps({'trials':[dict(category='WORDS',expected='BOOK',recording=rec)]}))
    return path


def test_exact_live_normalization_and_mapping(tmp_path):
    rows, attempts, counts = collect([export(tmp_path)])
    assert rows[0][2].shape == (30,63)
    assert rows[0][2][0,27] == pytest.approx(.2/(.2+1e-6))
    assert counts['train:BOOK'] == 1


def test_split_leakage_rejected(tmp_path):
    with pytest.raises(ValueError, match='Signer leakage'):
        collect([export(tmp_path),export(tmp_path,split='validation')])


def test_duplicate_model_inputs_rejected(tmp_path):
    with pytest.raises(ValueError, match='Duplicate'):
        collect([export(tmp_path),export(tmp_path,signer='b')])


@pytest.mark.parametrize('changes', [dict(rights_confirmed=False),dict(consent=False),dict(truncated=True),dict(label='BAD')])
def test_invalid_exports_fail_closed(tmp_path, changes):
    with pytest.raises(ValueError):
        collect([export(tmp_path,**changes)])


def test_test_features_not_processed(tmp_path):
    # Deliberately malformed test features must not be read by calibration prep.
    rows, _, _ = collect([export(tmp_path),export(tmp_path,split='test',signer='test-person',windows=[None])])
    assert len(rows) == 1
