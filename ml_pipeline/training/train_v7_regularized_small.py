"""
Training script for V7_REGULARIZED_SMALL experiment.
"""
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Masking, LSTM, Dropout, Dense
from tensorflow.keras.regularizers import L2
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import json

# Paths
DATA_DIR = r'ml_pipeline/datasets/processed/msasl100_v4_24'
TRAIN_DIR = os.path.join(DATA_DIR, 'train')
VAL_DIR = os.path.join(DATA_DIR, 'val')
LABELS_PATH = r'ml_pipeline/models/v4_24/word_labels.json'
MODEL_SAVE_DIR = r'ml_pipeline/models/v7_regularized_small'
MODEL_PATH = os.path.join(MODEL_SAVE_DIR, 'word_model.keras')

# Hyperparameters
BATCH_SIZE = 32
MAX_EPOCHS = 50
AUGMENTATION_SIGMA = 0.02  # Gaussian jitter sigma
L2_REG = 1e-4

# Load labels
with open(LABELS_PATH, 'r') as f:
    labels = json.load(f)
NUM_CLASSES = len(labels)
label_to_idx = {label: idx for idx, label in enumerate(labels)}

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

def augment_with_jitter(sequences, sigma=0.02):
    # sequences: (N, 30, 252)
    noise = np.random.normal(loc=0.0, scale=sigma, size=sequences.shape)
    return sequences + noise

def compute_class_weights(labels_list):
    total_samples = len(labels_list)
    class_counts = np.bincount(labels_list, minlength=NUM_CLASSES)
    # smoothed inverse frequency: total_samples / (num_classes * (class_counts + 1.0))
    class_weights = total_samples / (NUM_CLASSES * (class_counts + 1.0))
    return dict(enumerate(class_weights))

def create_model():
    model = Sequential([
        Masking(mask_value=0.0, input_shape=(30, 252)),
        LSTM(64, return_sequences=True, kernel_regularizer=L2(L2_REG)),
        Dropout(0.4),
        LSTM(64, kernel_regularizer=L2(L2_REG)),
        Dropout(0.4),
        Dense(NUM_CLASSES, activation='softmax', kernel_regularizer=L2(L2_REG))
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

def main():
    # Load data
    print("Loading training data...")
    X_train, y_train = load_sequences_from_folder(TRAIN_DIR)
    print(f"Training samples: {len(X_train)}")
    print("Loading validation data...")
    X_val, y_val = load_sequences_from_folder(VAL_DIR)
    print(f"Validation samples: {len(X_val)}")
    
    # Compute class weights
    class_weights = compute_class_weights(y_train)
    print("Class weights computed.")
    
    # Data augmentation: we'll create augmented datasets on the fly via tf.data or during training.
    # For simplicity, we'll create augmented copies and combine with original.
    # But note: the instruction says "original + Gaussian jitter", meaning we double the data?
    # We'll interpret as: for each original, we also have a jittered version.
    # So we'll create augmented training data by adding jitter to the original and concatenating.
    X_train_aug = augment_with_jitter(X_train, sigma=AUGMENTATION_SIGMA)
    X_train_combined = np.concatenate([X_train, X_train_aug], axis=0)
    y_train_combined = np.concatenate([y_train, y_train], axis=0)
    print(f"After augmentation, training samples: {len(X_train_combined)}")
    
    # Create model
    model = create_model()
    model.summary()
    
    # Callbacks
    early_stopping = EarlyStopping(
        monitor='val_accuracy',
        patience=5,
        restore_best_weights=True
    )
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=2,
        min_lr=1e-6
    )
    
    # Train
    history = model.fit(
        X_train_combined, y_train_combined,
        validation_data=(X_val, y_val),
        epochs=MAX_EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        callbacks=[early_stopping, reduce_lr],
        verbose=1
    )
    
    # Save model
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    model.save(MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")
    
    # Also save training history for evaluation
    history_path = os.path.join(MODEL_SAVE_DIR, 'training_history.json')
    # Convert history to serializable dict
    hist = {k: [float(v) for v in vs] for k, vs in history.history.items()}
    with open(history_path, 'w') as f:
        json.dump(hist, f)
    print(f"Training history saved to {history_path}")

if __name__ == '__main__':
    main()