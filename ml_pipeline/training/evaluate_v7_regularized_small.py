"""
Evaluation script for V7_REGULARIZED_SMALL experiment.
"""
import os
import numpy as np
import tensorflow as tf
import json
from sklearn.metrics import confusion_matrix, classification_report

# Paths
DATA_DIR = r'ml_pipeline/datasets/processed/msasl100_v4_24'
VAL_DIR = os.path.join(DATA_DIR, 'val')
LABELS_PATH = r'ml_pipeline/models/v4_24/word_labels.json'
MODEL_PATH = r'ml_pipeline/models/v7_regularized_small/word_model.keras'
HISTORY_PATH = r'ml_pipeline/models/v7_regularized_small/training_history.json'

# Load labels
with open(LABELS_PATH, 'r') as f:
    labels = json.load(f)
NUM_CLASSES = len(labels)
label_to_idx = {label: idx for idx, label in enumerate(labels)}
idx_to_label = {idx: label for idx, label in enumerate(labels)}

def load_sequences_from_folder(folder_path):
    sequences = []
    labels_list = []
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if file.endswith('.npy'):
                sequence = np.load(os.path.join(root, file))
                # Validate shape
                if sequence.shape != (30, 252):
                    raise ValueError(f"Unexpected shape {sequence.shape} for file {file}. Expected (30, 252).")
                sequences.append(sequence)
                class_name = os.path.basename(root)
                labels_list.append(label_to_idx[class_name])
    return np.array(sequences), np.array(labels_list)

def main():
    # Load validation data
    print("Loading validation data...")
    X_val, y_val = load_sequences_from_folder(VAL_DIR)
    print(f"Validation samples: {len(X_val)}")
    
    # Load model
    print("Loading model...")
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"Model parameters: {model.count_params():,}")
    
    # Predict
    y_pred_proba = model.predict(X_val, batch_size=32, verbose=0)
    y_pred = np.argmax(y_pred_proba, axis=1)
    
    # Accuracy
    accuracy = np.mean(y_pred == y_val)
    print(f"Validation accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Classification report
    report = classification_report(y_val, y_pred, target_names=labels, output_dict=True, zero_division=0)
    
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
    cm = confusion_matrix(y_val, y_pred, labels=list(range(NUM_CLASSES)))
    # Find top off-diagonal counts
    max_off = 0
    top_pairs = []
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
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
    
    # Load training history to get best epoch and training accuracy at best epoch
    if os.path.exists(HISTORY_PATH):
        with open(HISTORY_PATH, 'r') as f:
            history = json.load(f)
        # Find best epoch based on validation accuracy
        val_acc = history['val_accuracy']
        best_epoch = int(np.argmax(val_acc)) + 1  # epochs are 1-indexed
        best_val_acc = val_acc[best_epoch-1]
        # Training accuracy at that epoch
        train_acc = history['accuracy'][best_epoch-1]
        print(f"\nBest epoch: {best_epoch}")
        print(f"Training accuracy at best epoch: {train_acc:.4f} ({train_acc*100:.2f}%)")
        print(f"Validation accuracy at best epoch: {best_val_acc:.4f} ({best_val_acc*100:.2f}%)")
        train_val_gap = train_acc - best_val_acc
        print(f"Train-validation accuracy gap: {train_val_gap:.4f} ({train_val_gap*100:.2f}%)")
    else:
        print("Training history not found.")
        best_epoch = None
        train_acc = None
        train_val_gap = None
    
    # Comparison with V4 baseline
    v4_accuracy = 0.6154
    v4_macro_f1 = 0.5774
    print("\n=== Comparison with V4 Baseline ===")
    print(f"V4 Validation Accuracy: {v4_accuracy:.4f} ({v4_accuracy*100:.2f}%)")
    print(f"V4 Macro F1: {v4_macro_f1:.4f}")
    print(f"V7 Validation Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"V7 Macro F1: {macro_f1:.4f}")
    acc_diff = accuracy - v4_accuracy
    f1_diff = macro_f1 - v4_macro_f1
    print(f"Accuracy difference (V7 - V4): {acc_diff:.4f} ({acc_diff*100:.2f}%)")
    print(f"Macro F1 difference (V7 - V4): {f1_diff:.4f}")
    
    # Determine if generalization improved
    if acc_diff > 0:
        print("\nResult: V7_REGULARIZED_SMALL improved generalization over V4.")
    else:
        print("\nResult: V7_REGULARIZED_SMALL did not improve generalization over V4.")
    
    # Save evaluation results (optional)
    results = {
        'epoch': best_epoch,
        'train_accuracy_at_best': train_acc,
        'val_accuracy': accuracy,
        'val_accuracy_at_best': best_val_acc if 'best_val_acc' in locals() else None,
        'train_val_gap': train_val_gap,
        'macro_precision': macro_precision,
        'macro_recall': macro_recall,
        'macro_f1': macro_f1,
        'weighted_precision': weighted_precision,
        'weighted_recall': weighted_recall,
        'weighted_f1': weighted_f1,
        'top_confusion_pairs': [{'true': t, 'pred': p, 'count': c} for t, p, c in top_pairs[:10]],
        'v4_accuracy': v4_accuracy,
        'v4_macro_f1': v4_macro_f1,
        'accuracy_diff': acc_diff,
        'macro_f1_diff': f1_diff
    }
    results_path = os.path.join(r'ml_pipeline/models/v7_regularized_small', 'evaluation_results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nEvaluation results saved to {results_path}")

if __name__ == '__main__':
    main()