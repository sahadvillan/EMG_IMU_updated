"""
data_loader.py
==============
Handles all data loading, preprocessing, and sequence preparation
for the EMG-Only Knowledge Distillation pipeline.

Reuses the same dataset as the main project (emg_imu_dataset/)
without modifying it.
"""

import numpy as np
import json
from pathlib import Path
from tqdm import tqdm

from scipy.signal import butter, filtfilt, iirnotch
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras

# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────
TARGET_LEN = 400      # Fixed time steps per recording
EMG_CHANNELS = 8
IMU_AXES = 6          # acc (3) + gyro (3)
DATASET_DIR = Path(__file__).parent.parent / "emg_imu_dataset" / "dataset"


# ──────────────────────────────────────────────
# Signal Filters
# ──────────────────────────────────────────────
def notch_filter(sig, fs=200, freq=50.0, Q=30.0):
    """Remove 50 Hz powerline interference."""
    b, a = iirnotch(freq / (fs / 2), Q)
    return filtfilt(b, a, sig, axis=0)


def bandpass_filter(sig, fs=200, lowcut=20.0, highcut=90.0, order=4):
    """Isolate the physiological EMG frequency band (20–90 Hz)."""
    nyq = fs / 2
    b, a = butter(order, [lowcut / nyq, highcut / nyq], btype='band')
    return filtfilt(b, a, sig, axis=0)


def lowpass_filter(sig, fs=200, cutoff=20.0, order=4):
    """Low-pass Butterworth filter (used for IMU)."""
    nyq = fs / 2
    b, a = butter(order, cutoff / nyq, btype='low')
    return filtfilt(b, a, sig, axis=0)


def preprocess_emg(emg, fs=200):
    """Notch → Bandpass → return filtered signal."""
    emg_notched = notch_filter(emg, fs)
    emg_filtered = bandpass_filter(emg_notched, fs)
    return emg_filtered


def preprocess_imu(acc, gyro, fs=200):
    """Low-pass filter + z-score normalisation per axis."""
    acc_filt  = lowpass_filter(acc,  fs, cutoff=20.0)
    gyro_filt = lowpass_filter(gyro, fs, cutoff=20.0)
    acc_norm  = (acc_filt  - acc_filt.mean(axis=0))  / (acc_filt.std(axis=0)  + 1e-8)
    gyro_norm = (gyro_filt - gyro_filt.mean(axis=0)) / (gyro_filt.std(axis=0) + 1e-8)
    return acc_norm, gyro_norm


# ──────────────────────────────────────────────
# JSON Parsing
# ──────────────────────────────────────────────
def _parse_imu_field(sample, key, alt_key=None):
    val = sample.get(key) or (sample.get(alt_key) if alt_key else None)
    if val is None:
        raise KeyError(f'Missing IMU field: {key}')
    if isinstance(val, list):
        return val
    elif isinstance(val, dict):
        if 'w' in val:  # quaternion → drop W
            return [val['x'], val['y'], val['z'], val['w']]
        return [val['x'], val['y'], val['z']]
    raise ValueError(f'Unexpected IMU field type: {type(val)}')


def load_sample(filepath):
    with open(filepath, 'r') as f:
        data = json.load(f)
    emg    = np.array(data['emg']['data'], dtype=np.float32)
    emg_fs = data['emg']['frequency']
    imu_data = data['imu']['data']
    acc  = np.array([_parse_imu_field(s, 'acceleration', 'accelerometer') for s in imu_data], dtype=np.float32)
    gyro = np.array([_parse_imu_field(s, 'gyroscope')                     for s in imu_data], dtype=np.float32)
    imu_fs = data['imu']['frequency']
    return {'emg': emg, 'acc': acc, 'gyro': gyro, 'emg_fs': emg_fs, 'imu_fs': imu_fs, 'duration': data['duration']}


def load_dataset(data_path=DATASET_DIR, max_per_class=30):
    samples, labels = [], []
    letter_dirs = sorted([d for d in data_path.iterdir() if d.is_dir()])
    for letter_dir in tqdm(letter_dirs, desc='Loading dataset'):
        letter = letter_dir.name
        json_files = sorted(letter_dir.glob('*.json'))[:max_per_class]
        for fpath in json_files:
            try:
                samples.append(load_sample(fpath))
                labels.append(letter)
            except Exception as e:
                print(f'  Skipping {fpath.name}: {e}')
    return samples, labels


# ──────────────────────────────────────────────
# Sequence Preparation
# ──────────────────────────────────────────────
def prepare_sequences(samples, labels, le):
    """
    Prepare (X_emg, X_imu, y) tensors for Teacher training,
    and (X_emg, y) tensors for Student training.

    Returns:
        X_emg : (N, 400, 8)  — preprocessed EMG sequences
        X_imu : (N, 400, 6)  — preprocessed IMU sequences (acc+gyro)
        y     : (N,)         — integer class labels
    """
    X_emg, X_imu, y_out = [], [], []
    for s, lbl in zip(samples, labels):
        ef       = preprocess_emg(s['emg'], s['emg_fs'])
        acc_n, gyr = preprocess_imu(s['acc'], s['gyro'], s['imu_fs'])
        imu_cat  = np.concatenate([acc_n, gyr], axis=1)

        n = min(ef.shape[0], imu_cat.shape[0], TARGET_LEN)
        ef = ef[:n]; imu_cat = imu_cat[:n]

        if n < TARGET_LEN:
            ef      = np.pad(ef,      ((0, TARGET_LEN - n), (0, 0)))
            imu_cat = np.pad(imu_cat, ((0, TARGET_LEN - n), (0, 0)))

        X_emg.append(ef.astype(np.float32))
        X_imu.append(imu_cat.astype(np.float32))
        y_out.append(le.transform([lbl])[0])

    return np.array(X_emg), np.array(X_imu), np.array(y_out)


def build_datasets(test_size=0.2, random_state=42):
    """
    Full pipeline: load → preprocess → split → scale.

    Returns a dict with everything needed for training:
        - X_emg_tr_n, X_emg_te_n  : normalized EMG sequences
        - X_imu_tr_n, X_imu_te_n  : normalized IMU sequences
        - y_tr_cat, y_te_cat       : one-hot labels
        - y_tr_seq, y_te_seq       : integer labels
        - le                       : fitted LabelEncoder
        - n_classes                : number of gesture classes
        - emg_scaler, imu_scaler   : fitted StandardScalers (for inference)
    """
    samples, labels = load_dataset()
    le = LabelEncoder()
    y  = le.fit_transform(labels)
    n_classes = len(le.classes_)

    X_emg_all, X_imu_all, y_seq = prepare_sequences(samples, labels, le)

    idx_tr, idx_te = train_test_split(
        np.arange(len(y_seq)), test_size=test_size, random_state=random_state, stratify=y_seq
    )
    X_emg_tr, X_emg_te = X_emg_all[idx_tr], X_emg_all[idx_te]
    X_imu_tr, X_imu_te = X_imu_all[idx_tr], X_imu_all[idx_te]
    y_tr_seq, y_te_seq  = y_seq[idx_tr],     y_seq[idx_te]

    # Scale each modality independently across the time+channel axes
    emg_sc = StandardScaler()
    X_emg_tr_n = emg_sc.fit_transform(X_emg_tr.reshape(-1, EMG_CHANNELS)).reshape(X_emg_tr.shape)
    X_emg_te_n = emg_sc.transform    (X_emg_te.reshape(-1, EMG_CHANNELS)).reshape(X_emg_te.shape)

    imu_sc = StandardScaler()
    X_imu_tr_n = imu_sc.fit_transform(X_imu_tr.reshape(-1, IMU_AXES)).reshape(X_imu_tr.shape)
    X_imu_te_n = imu_sc.transform    (X_imu_te.reshape(-1, IMU_AXES)).reshape(X_imu_te.shape)

    y_tr_cat = keras.utils.to_categorical(y_tr_seq, n_classes)
    y_te_cat = keras.utils.to_categorical(y_te_seq, n_classes)

    print(f"\n[OK] Dataset ready.")
    print(f"   Train: {X_emg_tr_n.shape[0]} | Test: {X_emg_te_n.shape[0]}")
    print(f"   EMG shape: {X_emg_tr_n.shape[1:]} | IMU shape: {X_imu_tr_n.shape[1:]}")
    print(f"   Classes: {n_classes}")

    return {
        "X_emg_tr":  X_emg_tr_n,
        "X_emg_te":  X_emg_te_n,
        "X_imu_tr":  X_imu_tr_n,
        "X_imu_te":  X_imu_te_n,
        "y_tr_cat":  y_tr_cat,
        "y_te_cat":  y_te_cat,
        "y_tr_seq":  y_tr_seq,
        "y_te_seq":  y_te_seq,
        "le":        le,
        "n_classes": n_classes,
        "emg_scaler": emg_sc,
        "imu_scaler": imu_sc,
    }
