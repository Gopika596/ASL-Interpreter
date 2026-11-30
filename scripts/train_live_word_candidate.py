"""Optional isolated 10-word candidate from eligible browser recordings, never auto-deployed.

No restricted source data or baseline weights are loaded. Run only AFTER reviewing
the capture manifest, signer permissions, and validation-only calibration results.
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--confirm-recording-rights', action='store_true')
    args = parser.parse_args()
    if not args.confirm_recording_rights:
        parser.error('Review and confirm rights for every recording before training.')
    manifest = json.loads((args.data / 'manifest.json').read_text())
    from prepare_live_captures import collect, WORDS
    import hashlib
    paths = [Path(item['path']) for item in manifest['inputs']]
    for path, item in zip(paths, manifest['inputs']):
        if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
            raise ValueError('Source export changed since preparation.')
    rows, _, _ = collect(paths)  # Recheck provenance/leakage and reconstruct from original exports.
    if manifest['labels'] != WORDS:
        raise ValueError('Unexpected label mapping.')
    sets = {}
    for split in ('train','validation'):
        selected = [r for r in rows if r[0] == split]
        if not selected or set(r[1] for r in selected) != set(WORDS):
            raise ValueError(f'{split} must cover all ten words before training.')
        sets[split] = (np.stack([r[2] for r in selected]), np.array([WORDS.index(r[1]) for r in selected]))
    args.out.mkdir(parents=True, exist_ok=False)
    import tensorflow as tf
    from sklearn.metrics import classification_report
    tf.keras.utils.set_random_seed(42)
    X, y = sets['train']; V, vy = sets['validation']
    model = tf.keras.Sequential([
        tf.keras.layers.Input((30,63)),
        tf.keras.layers.LSTM(64, kernel_regularizer=tf.keras.regularizers.l2(1e-4)),
        tf.keras.layers.Dropout(.4), tf.keras.layers.Dense(10, activation='softmax')])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    counts = np.bincount(y, minlength=10)
    weights = {i:float(len(y)/(10*n)) for i,n in enumerate(counts)}
    history = model.fit(X,y,validation_data=(V,vy),class_weight=weights,batch_size=16,epochs=80,
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_loss',patience=10,restore_best_weights=True),
                   tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss',patience=4,factor=.5),
                   tf.keras.callbacks.ModelCheckpoint(str(args.out/'best.keras'),monitor='val_loss',save_best_only=True)])
    predictions = model.predict(V,verbose=0).argmax(1)
    report = classification_report(vy,predictions,labels=list(range(10)),target_names=WORDS,output_dict=True,zero_division=0)
    for name, value in [('labels.json',WORDS),('history.json',history.history),('validation_report.json',report)]:
        (args.out/name).write_text(json.dumps(value,indent=2))
    print('Candidate only: ten outputs, incompatible with deployed 100-index labels. No test evaluation or deployment.')


if __name__ == '__main__':
    main()
