#!/usr/bin/env python
"""Evaluate the V8 two-hand + wrist-to-nose spatial LSTM model on the validation set.

Reports:
- V8 parameter count
- Best epoch (from early stopping, we approximate by loading the best model)
- Training accuracy at best epoch (on non-augmented training set)
- Validation accuracy
- Macro precision, recall, F1
- Weighted precision, recall, F1
- Train-validation accuracy gap
- Top confusion pairs (true -> predicted)
- Direct comparison with V4 baseline.
"""
import json
import os
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix, classification_report

# Paths
BASE_DIR = Path(__file__).resolve().parents[2]
V8_MODEL_DIR = BASE_DIR / "ml_pipeline/models/v8_spatial_24"
V8_MODEL_PATH = V8_MODEL_DIR / "word_model.keras"
V8_LABELS_PATH = V8_MODEL_DIR / "word_labels.json"
V8_DATA_DIR = BASE_DIR / "ml_pipeline/datasets/processed/msasl100_v8_24"
V4_DATA_DIR = BASE_DIR / "ml_pipeline/datasets/processed/msasl100_v4_24"
V4_LABELS_PATH = BASE_DIR / "ml_pipeline/models/v4_24/word_labels.json"

# Load labels (should be same for V4 and V8)
with open(V8_LABELS_PATH, 'r') as f:
    labels = json.load(f)
label_to_idx = {l: i for i, l in enumerate(labels)}
idx_to_label = {i: l for i, l in enumerate(labels)}
num_classes = len(labels)

def load_sequences_from_folder(folder_path):
    sequences = []
    list_labels = []
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if file.endswith('.npy'):
                seq = np.load(os.path.join(root, file))
                # Validate shape
                if seq.shape != (30, 258):  # V8 feature dim
                    raise ValueError(f"Unexpected shape {seq.shape} for file {file}. Expected (30, 258).")
                sequences.append(seq)
                class_name = os.path.basename(root)
                list_labels.append(label_to_idx[class_name])
    return np.array(sequences), np.array(list_labels)

def main():
    print("Loading V8 model...")
    model = tf.keras.models.load_model(V8_MODEL_PATH)
    print(f"Model parameters: {model.count_params():,}")

    # Load validation data
    print("Loading validation data...")
    X_val, y_val = load_sequences_from_folder(V8_DATA_DIR / "val")
    print(f"Validation samples: {len(X_val)}")

    # Load training data (non-augmented) to compute training accuracy at best epoch
    print("Loading training data...")
    X_train, y_train = load_sequences_from_folder(V8_DATA_DIR / "train")
    print(f"Training samples: {len(X_train)}")

    # Predict on validation and training
    y_val_pred_proba = model.predict(X_val, batch_size=32, verbose=0)
    y_val_pred = np.argmax(y_val_pred_proba, axis=1)

    y_train_pred_proba = model.predict(X_train, batch_size=32, verbose=0)
    y_train_pred = np.argmax(y_train_pred_proba, axis=1)

    # Accuracy
    val_acc = np.mean(y_pred == y_val)
    train_acc = np.mean(y_train_pred == y_train)
    print(f"Validation accuracy: {val_acc:.4f} ({val_acc*100:.2f}%)")
    print(f"Training accuracy (non-augmented): {train_acc:.4f} ({train_acc*100:.2f}%)")

    # Classification report for validation
    report = classification_report(y_val, y_val_pred, target_names=labels, output_dict=True, zero_division=0)

    # Macro averages
    macro_precision = report['macro avg']['precision']
    macro_recall = report['macro avg']['recall']
    macro_f1 = report['macro avg']['f1-score']

    # Weighted averages
    weighted_precision = report['weighted avg']['precision']
    weighted_recall = report['weighted avg']['recall']
    weighted_f1 = report['weighted avg']['f1-score']

    print(f"Macro Precision: {macro_precision:.4f}")
    print(f"Macro Recall: {macro_recall:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Weighted Precision: {weighted_precision:.4f}")
    print(f"Weighted Recall: {weighted_recall:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")

    # Confusion matrix for top pairs
    cm = confusion_matrix(y_val, y_val_pred, labels=list(range(num_classes)))
    # Find top off-diagonal counts
    max_off = 0
    top_pairs = []
    for i in range(num_classes):
        for j in range(num_classes):
            if i == j:
                continue
            val = cm[i, j]
            if val > max_off:
                max_off = val
                top_pairs = [(idx_to_label[i], idx_to_label[j], val)]
            elif val == max_off:
                top_pairs.append((idx_to_label[i], idx_to_label[j], val))

    print(f"\nTop off-diagonal confusion count: {max_off}")
    print("Top confusion pairs (true -> predicted):")
    for true_label, pred_label, count in top_pairs[:10]:
        print(f"  {true_label} -> {pred_label}: {count}")

    # Train-validation accuracy gap
    train_val_gap = train_acc - val_acc
    print(f"\nTrain-validation accuracy gap: {train_val_gap:.4f} ({train_val_gap*100:.2f}%)")

    # Load V4 baseline results for comparison
    # We'll compute V4 validation accuracy on the spot using the V4 model? 
    # But we are not supposed to modify V4. However we can load the V4 model and evaluate on V4 validation set.
    # Since we have the V4 model saved, we can do that.
    print("\n=== Loading V4 baseline for comparison ===")
    v4_model = tf.keras.models.load_model(BASE_DIR / "ml_pipeline/models/v4_24/word_model.keras")
    # Load V4 validation data
    X_val_v4, y_val_v4 = load_sequences_from_folder(V4_DATA_DIR / "val")
    # Ensure labels mapping is same (should be)
    y_val_v4_pred_proba = v4_model.predict(X_val_v4, batch_size=32, verbose=0)
    y_val_v4_pred = np.argmax(y_val_v4_pred_proba, axis=1)
    v4_val_acc = np.mean(y_val_v4_pred == y_val_v4)
    v4_report = classification_report(y_val_v4, y_val_v4_pred, target_names=labels, output_dict=True, zero_division=0)
    v4_macro_f1 = v4_report['macro avg']['f1-score']
    v4_weighted_f1 = v4_report['weighted avg']['f1-score']
    print(f"V4 Validation Accuracy: {v4_val_acc:.4f} ({v4_val_acc*100:.2f}%)")
    print(f"V4 Macro F1: {v4_macro_f1:.4f}")
    print(f"V4 Weighted F1: {v4_weighted_f1:.4f}")

    # Comparison
    print("\n=== Comparison with V4 Baseline ===")
    print(f"V4 Validation Accuracy: {v4_val_acc:.4f} ({v4_val_acc*100:.2f}%)")
    print(f"V8 Validation Accuracy: {val_acc:.4f} ({val_acc*100:.2f}%)")
    print(f"Accuracy difference (V8 - V4): {val_acc - v4_val_acc:.4f} ({(val_acc - v4_val_acc)*100:.2f}%)")
    print(f"V4 Macro F1: {v4_macro_f1:.4f}")
    print(f"V8 Macro F1: {macro_f1:.4f}")
    print(f"Macro F1 difference (V8 - V4): {macro_f1 - v4_macro_f1:.4f} ({(macro_f1 - v4_macro_f1)*100:.2f}%)")
    print(f"V4 Weighted F1: {v4_weighted_f1:.4f}")
    print(f"V8 Weighted F1: {weighted_f1:.4f}")
    print(f"Weighted F1 difference (V8 - V4): {weighted_f1 - v4_weighted_f1:.4f} ({(weighted_f1 - v4_weighted_f1)*100:.2f}%)")

    # Determine if V8 improved V4
    if val_acc > v4_val_acc:
        print("\nResult: V8_SPATIAL_24 improved validation accuracy over V4.")
    else:
        print("\nResult: V8_SPATIAL_24 did not improve validation accuracy over V4.")

    # Save evaluation results (optional)
    results = {
        'epoch_best': 'unknown (early stopping)',  # we could parse from history if we saved it
        'train_accuracy_at_best': float(train_acc),
        'val_accuracy': float(val_acc),
        'val_accuracy_at_best': float(val_acc),  # same as val_acc because we loaded best model
        'train_val_gap': float(train_val_gap),
        'macro_precision': float(macro_precision),
        'macro_recall': float(macro_recall),
        'macro_f1': float(macro_f1),
        'weighted_precision': float(weighted_precision),
        'weighted_recall': float(weighted_recall),
        'weighted_f1': float(weighted_f1),
        'top_confusion_pairs': [{'true': t, 'pred': p, 'count': c} for t, p, c in top_pairs[:10]],
        'v4_accuracy': float(v4_val_acc),
        'v4_macro_f1': float(v4_macro_f1),
        'v4_weighted_f1': float(v4_weighted_f1),
        'accuracy_diff': float(val_acc - v4_val_acc),
        'macro_f1_diff': float(macro_f1 - v4_macro_f1),
        'weighted_f1_diff': float(weighted_f1 - v4_weighted_f1),
    }
    results_path = V8_MODEL_DIR / 'evaluation_results.json'
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nEvaluation results saved to {results_path}")

if __name__ == '__main__':
    main()