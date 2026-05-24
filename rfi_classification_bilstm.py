import pandas as pd
import numpy as np
import glob
import os
import h5py
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Bidirectional,LSTM, Dense, Dropout
from sklearn.model_selection import train_test_split
from sklearn.utils import class_weight
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import precision_recall_curve, classification_report, confusion_matrix, f1_score

"""
RFI Detection Pipeline using Bidirectional LSTM
Author: Panagiota Kostarellou

NOTE: The file paths provided in this script are placeholders/examples.
The actual datasets cannot be published due to privacy restrictions.
"""


spec_dir = "data/"    # spectrogram file & label path
spec_pattern = "FRB*.csv"           # pattern for spectrogram files
label_prefix = "rfi_channels_"      # label files rfi_channels_<basename>.csv
save_preds = True                   # save per-file prediction CSVs
random_seed = 42

# training params
batch_size = 16
epochs = 80
learning_rate = 5e-5
early_patience = 10

# oversampling target proportion of positives in training set 
oversample_target_pos_ratio = 0.15


# BiLSTM architecture param
units_1 = 128
units_2 = 64
dropout_rate = 0.3

np.random.seed(random_seed)
tf.random.set_seed(random_seed)

# ----------------- MAD Normalization-------------------------

def mad_normalize(arr, eps=1e-6, clip_val=1e2):
    med = np.median(arr, axis=1, keepdims=True)
    mad = np.median(np.abs(arr - med), axis=1, keepdims=True)
    mad = np.maximum(mad, eps)            # safety floor
    out = (arr - med) / (mad * 1.4826)
    out = np.clip(out, -clip_val, clip_val)  # αποφυγή overflow
    return out

#------------------ Ovesampling---------------------------------
def oversample_repeat(X, y, target_pos_ratio=0.15, random_state=42):
    np.random.seed(random_state)
    pos_idx = np.where(y==1)[0]
    neg_idx = np.where(y==0)[0]
    if len(pos_idx) == 0:
        return X, y
    desired_pos = int(target_pos_ratio * len(y) / (1 - target_pos_ratio))
    mult = max(1, desired_pos // max(1, len(pos_idx)))
    X_pos = np.repeat(X[pos_idx], mult, axis=0)
    y_pos = np.repeat(y[pos_idx], mult, axis=0)
    X_bal = np.vstack([X, X_pos])
    y_bal = np.hstack([y, y_pos])
    perm = np.random.permutation(len(y_bal))
    return X_bal[perm], y_bal[perm]


# ---------- Load all files and build dataset---------------------

spec_files = sorted(glob(os.path.join(spec_dir, spec_pattern)))
X_list = []
y_list = []
file_channel_idx = []   # for mapping predictions back to original channel numbers
file_names = []

if len(spec_files) == 0:
    raise RuntimeError(f"No files found with pattern {os.path.join(spec_dir, spec_pattern)}")

for sp in spec_files:
    base = os.path.basename(sp).replace(".csv", "")
    label_path = os.path.join(spec_dir, f"{label_prefix}{base}.csv")
    if not os.path.exists(label_path):
        print(f"Skip {base}: no label file {label_path}")
        continue

    # load raw spectrogram 
    spec_raw = pd.read_csv(sp, header=None)
    labels_df = pd.read_csv(label_path)

    # original channel indices: if 'channel' col exists use it, else use arange
    if 'channel' in labels_df.columns:
        orig_channel_indices = labels_df['channel'].values
    else:
        orig_channel_indices = np.arange(len(labels_df))

    # mask rows that are NOT all-NaN while keeping these channels
    mask_valid = ~spec_raw.isna().all(axis=1).values
    kept_orig_idxs = orig_channel_indices[mask_valid]

    # Apply mask & check lengths
    spec_filtered = spec_raw[mask_valid].values.astype(np.float32)   # (kept_channels, time)
    labels_filtered = labels_df['is_rfi_mad'].values[mask_valid].astype(np.uint8)

    if spec_filtered.shape[0] != labels_filtered.shape[0]:
        print(f"WARNING length mismatch for {base}: spec {spec_filtered.shape[0]} vs labels {labels_filtered.shape[0]}")
        min_len = min(spec_filtered.shape[0], labels_filtered.shape[0])
        spec_filtered = spec_filtered[:min_len]
        labels_filtered = labels_filtered[:min_len]
        kept_orig_idxs = kept_orig_idxs[:min_len]

    # MAD normalization per-channel
    spec_norm = mad_normalize(spec_filtered)

    # reshape for LSTM (samples=channels, timesteps, features=1)
    X_list.append(spec_norm[:, :, None])
    y_list.append(labels_filtered)
    file_channel_idx.append(kept_orig_idxs)
    file_names.append(base)

# concatenate
X_all = np.vstack(X_list)
y_all = np.hstack(y_list)
print("Loaded samples (channels):", X_all.shape[0], "timesteps:", X_all.shape[1])

# compute file slices for mapping
file_slices = []
start = 0
for arr in X_list:
    n = arr.shape[0]
    file_slices.append((start, start+n))
    start += n

#----------------- Replace NaN values with zeros-------------------
X_all[np.isnan(X_all)] = 0.0

# ----------------- Train/test split-------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_all, y_all, test_size=0.2, random_state=random_seed, stratify=y_all)

print("Train samples:", X_train.shape[0], "Test samples:", X_test.shape[0])
print("Train positive ratio:", y_train.mean(), "Test positive ratio:", y_test.mean())

# -------------- Oversample positives ----------------------------
X_tr_os, y_tr_os = oversample_repeat(X_train, y_train, target_pos_ratio=oversample_target_pos_ratio, random_state=random_seed)
print("After oversampling train shape:", X_tr_os.shape, "pos count:", y_tr_os.sum())

# ---------------- Class weights ----------------------------------
W_RFI = 3  # Weights for RFI channels
W_CLEAN = 0.5  # Weights for clean channels

class_weights = {0: W_CLEAN, 1: W_RFI}
print(f"Class weights: {class_weights}")



# ---------- Checking for  NaN / Inf in arrays --------------------
print("X_train: shape", X_train.shape, "dtype", X_train.dtype)
print("X_train any NaN?", np.isnan(X_train).any(), " any Inf?", np.isinf(X_train).any())
print("X_train min/max:", np.nanmin(X_train), np.nanmax(X_train))

print("y_train: shape", y_train.shape, "dtype", y_train.dtype)
print("unique y_train:", np.unique(y_train)[:10])
print("y_train any NaN?", np.isnan(y_train).any(), " any Inf?", np.isinf(y_train).any())


# ------------ Build model (BiLSTM) -----------------------------
timesteps = X_tr_os.shape[1]
features = X_tr_os.shape[2]

optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate, clipnorm=1.0)

model = Sequential([
    Bidirectional(LSTM(units_1, return_sequences=True, activation='tanh'), input_shape=(timesteps, features)),
    Dropout(dropout_rate),
    Bidirectional(LSTM(units_2, return_sequences=False, activation='tanh')),
    Dropout(dropout_rate),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer=optimizer,
              loss='binary_crossentropy',
              metrics=['accuracy', tf.keras.metrics.Recall(name='recall'), tf.keras.metrics.Precision(name='precision')])

model.summary()


# ------------------ Train -----------------------------
early_stop = EarlyStopping(monitor='val_loss', patience=early_patience, restore_best_weights=True)
history = model.fit(X_tr_os, y_tr_os, validation_data=(X_test, y_test),
                    epochs=epochs, batch_size=batch_size,class_weight=class_weights, callbacks=[early_stop], verbose=2)



#--------------------- Save Model-------------------------------
save_path = 'models/'
model_filename = ('bilstm_rfi_detector.keras')

os.makedirs(save_path, exist_ok=True) # Create file if does not exist

full_path = os.path.join(save_path, model_filename)
model.save(full_path)

print(f"Model saved successfully at: {full_path}")

# -------------- Predict on test, tune threshold by F1---------------
y_prob_test = model.predict(X_test).ravel()
prec, rec, thr = precision_recall_curve(y_test, y_prob_test)
f1 = 2 * prec * rec / (prec + rec + 1e-12)
best_idx = np.nanargmax(f1)
best_thr = thr[best_idx] if best_idx < len(thr) else 0.5
print("Best threshold by F1:", best_thr, "F1:", f1[best_idx], "prec:", prec[best_idx], "rec:", rec[best_idx])

#-----Classification report & Confusion matrix at best threshold-------
y_pred_test = (y_prob_test >= best_thr).astype(int)
print("Classification report (TEST at best_thr):")
print(classification_report(y_test, y_pred_test, digits=4))
print("Confusion matrix (test):\n", confusion_matrix(y_test, y_pred_test))

#----------- Training & Validation losses plot---------------------
plt.plot(history.history['loss'], label='train_loss')
plt.plot(history.history['val_loss'], label='val_loss')
plt.legend()
plt.show()


#-------------- Find RFI function----------------------------------
def find_rfi_channels(model, spec_filepath, best_threshold=best_thr, header=None, skiprows=0):
    """
    Locates RFI channels in unseen spectrograms using the BiLSTM.

    - model: Trained model Keras (BiLSTM).
    - spec_filepath: Path for the unseen spectrogram file.
    - best_threshold: Best threshold from the P-R Curve.
    """
    print(f"Processing file: {os.path.basename(spec_filepath)}")

    # Load and filter spectrogram
    spec_raw = pd.read_csv(spec_filepath, header=header, skiprows=skiprows)
    
    # Keep rows that are not entirely NaN
    mask_valid = ~spec_raw.isna().all(axis=1).values
    spec_filtered = spec_raw[mask_valid].values.astype(np.float32)

    # Original channel index
    original_channel_indices = np.where(mask_valid)[0]

    # MAD Normalization per-channel
    spec_norm = mad_normalize(spec_filtered)

    # Replace invalid numerical values
    spec_norm[np.isnan(spec_norm)] = 0.0
    spec_norm[np.isinf(spec_norm)] = 0.0

    # Reshape for LSTM input
    X_inference = spec_norm[:, :, None]

    print(f"Total number of channels: {X_inference.shape[0]}")

    # Prediction
    if X_inference.shape[0] == 0:
        return {"rfi_channels": [], "rfi_probs": []}

    # model.predict for all the channels
    y_prob_all = model.predict(X_inference).ravel()


    # Thresholding
    y_pred_rfi = (y_prob_all >= best_threshold).astype(int)

    # Filter only the channels flagged as RFI
    rfi_mask = y_pred_rfi.astype(bool)

    # List with the original channel indices before Nan filtering
    rfi_channels = original_channel_indices[rfi_mask]
    rfi_probs = y_prob_all[rfi_mask]

    print(f"Detected {len(rfi_channels)} RFI channels.")

    return {
        "rfi_channels": rfi_channels.tolist(),
        "rfi_probs": rfi_probs.tolist(),
        "full_prediction_mask": y_pred_rfi 
    }


#--------------------------- Example usage------------------------------------
if __name__ == "__main__":
    
    # Load the model using Keras
    model_path = 'models/bilstm_rfi_detector.keras'
    
    try:
        model = tf.keras.models.load_model(model_path) 
        best_thr = 0.986  # from precision-recall
        
        sample_h5 = "data/FRB20181220A_23232723_beamformed_dedisp.h5"
        
        # Open H5 file 
        print(f"Opening sample file for inference: {sample_h5}")
        with h5py.File(sample_h5, "r") as f_ex:
            pulse_ex = f_ex['dedispersed'][:]
            
        df_ex = pd.DataFrame(pulse_ex)
        df_ex.to_csv('FRB20181220A.csv', index=False, header=False)

        new_file = 'FRB20181220A.csv'

        # Detecting
        rfi_results = find_rfi_channels(
            model=model,            
            spec_filepath=new_file,
            best_threshold=best_thr,
            header=None 
        )

        print("\nResults:")
        print("Channels with RFI:", rfi_results['rfi_channels'])
        print("Possibility of RFI:", rfi_results['rfi_probs'])
        
    except Exception as e:
        print("\n[Notice] Example usage skipped or file not found.")
        print(f"Details: {e}")
        print("This is expected if you haven't placed the model or the .h5 dataset in the local directories.")
