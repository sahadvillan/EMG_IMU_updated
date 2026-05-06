"""
models.py
=========
Defines three models for the Knowledge Distillation pipeline:

  1. Teacher  — Full EMG + IMU dual-branch CNN-LSTM (same as main project)
  2. Student  — EMG-only CNN-LSTM (same architecture depth, no IMU branch)
  3. Baseline — Identical Student architecture, but trained WITHOUT distillation
                (used as a comparison reference)

The Distiller (training logic) is in train_distillation.py.

Distillation Point:
  - The LSTM output vector (128-dim) from the Teacher is used as the "soft target".
  - The Student is trained to simultaneously:
      a) Minimize categorical cross-entropy against the true labels (task loss).
      b) Minimize MSE between its own LSTM output and the Teacher's LSTM output (distillation loss).
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

TARGET_LEN    = 400
EMG_CHANNELS  = 8
IMU_AXES      = 6
LSTM_UNITS    = 128


# ─────────────────────────────────────────────────────────────────
# 1. TEACHER MODEL  —  EMG + IMU dual-branch CNN-LSTM
# ─────────────────────────────────────────────────────────────────
def build_teacher(n_classes=26, emg_shape=(TARGET_LEN, EMG_CHANNELS), imu_shape=(TARGET_LEN, IMU_AXES)):
    """
    Full multimodal model (mirrors the main project's architecture).
    The intermediate LSTM output is also exposed so the Student can learn from it.

    Returns:
        teacher_full  : the full classification model (for training)
        teacher_feat  : model that outputs the LSTM embedding (for distillation)
    """
    # ── EMG branch ──────────────────────────────────────
    emg_in = keras.Input(shape=emg_shape, name='teacher_emg_input')
    x_e = layers.Conv1D(64,  kernel_size=5, padding='same', activation='relu')(emg_in)
    x_e = layers.BatchNormalization()(x_e)
    x_e = layers.Conv1D(128, kernel_size=5, padding='same', activation='relu')(x_e)
    x_e = layers.BatchNormalization()(x_e)
    x_e = layers.MaxPooling1D(pool_size=4)(x_e)
    x_e = layers.Dropout(0.3)(x_e)
    x_e = layers.Conv1D(128, kernel_size=3, padding='same', activation='relu')(x_e)
    x_e = layers.MaxPooling1D(pool_size=4)(x_e)

    # ── IMU branch ──────────────────────────────────────
    imu_in = keras.Input(shape=imu_shape, name='teacher_imu_input')
    x_i = layers.Conv1D(32, kernel_size=5, padding='same', activation='relu')(imu_in)
    x_i = layers.BatchNormalization()(x_i)
    x_i = layers.Conv1D(64, kernel_size=5, padding='same', activation='relu')(x_i)
    x_i = layers.BatchNormalization()(x_i)
    x_i = layers.MaxPooling1D(pool_size=4)(x_i)
    x_i = layers.Dropout(0.3)(x_i)
    x_i = layers.Conv1D(64, kernel_size=3, padding='same', activation='relu')(x_i)
    x_i = layers.MaxPooling1D(pool_size=4)(x_i)

    # ── Fusion + LSTM ────────────────────────────────────
    fused = layers.Concatenate(axis=-1, name='fusion')([x_e, x_i])
    lstm_out = layers.LSTM(LSTM_UNITS, return_sequences=False, dropout=0.3,
                            recurrent_dropout=0.1, name='teacher_lstm')(fused)

    # ── Classification head ──────────────────────────────
    x   = layers.Dense(64, activation='relu')(lstm_out)
    x   = layers.Dropout(0.3)(x)
    out = layers.Dense(n_classes, activation='softmax', name='teacher_output')(x)

    teacher_full = keras.Model(
        inputs=[emg_in, imu_in], outputs=out, name='Teacher_EMG_IMU'
    )
    teacher_feat = keras.Model(
        inputs=[emg_in, imu_in], outputs=lstm_out, name='Teacher_LSTM_Embedding'
    )
    return teacher_full, teacher_feat


# ─────────────────────────────────────────────────────────────────
# 2. STUDENT MODEL  —  EMG-only CNN-LSTM (with distillation head)
# ─────────────────────────────────────────────────────────────────
def build_student(n_classes=26, emg_shape=(TARGET_LEN, EMG_CHANNELS)):
    """
    EMG-only model. Architecturally symmetric to the Teacher's EMG branch
    but with an extra projection layer to match the Teacher's LSTM embedding space.

    Returns:
        student_full  : full model — outputs (class_probs, lstm_embedding)
        student_infer : inference-only model — outputs class_probs only (for deployment)
    """
    emg_in = keras.Input(shape=emg_shape, name='student_emg_input')

    # ── CNN feature extractor (same depth as Teacher's EMG branch) ──
    x = layers.Conv1D(64,  kernel_size=5, padding='same', activation='relu')(emg_in)
    x = layers.BatchNormalization()(x)
    x = layers.Conv1D(128, kernel_size=5, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=4)(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Conv1D(128, kernel_size=3, padding='same', activation='relu')(x)
    x = layers.MaxPooling1D(pool_size=4)(x)

    # ── LSTM ─────────────────────────────────────────────────────────
    lstm_out = layers.LSTM(LSTM_UNITS, return_sequences=False, dropout=0.3,
                            recurrent_dropout=0.1, name='student_lstm')(x)

    # ── Projection head: maps Student LSTM space → Teacher LSTM space ─
    # This is the "distillation target" that is trained to match the Teacher.
    proj = layers.Dense(LSTM_UNITS, activation='linear', name='distill_projection')(lstm_out)

    # ── Classification head ───────────────────────────────────────────
    z   = layers.Dense(64, activation='relu')(lstm_out)
    z   = layers.Dropout(0.3)(z)
    out = layers.Dense(n_classes, activation='softmax', name='student_output')(z)

    # Full model exposes both outputs so we can compute distillation loss
    student_full = keras.Model(
        inputs=emg_in, outputs=[out, proj], name='Student_EMG_Distilled'
    )
    # Inference model — only the classification output
    student_infer = keras.Model(
        inputs=emg_in, outputs=out, name='Student_EMG_Inference'
    )
    return student_full, student_infer


# ─────────────────────────────────────────────────────────────────
# 3. BASELINE MODEL  —  EMG-only, NO distillation (comparison)
# ─────────────────────────────────────────────────────────────────
def build_emg_baseline(n_classes=26, emg_shape=(TARGET_LEN, EMG_CHANNELS)):
    """
    Identical EMG-only architecture as the Student, but trained with
    standard cross-entropy only (no Teacher guidance).
    Used to quantify the accuracy gained purely from distillation.
    """
    emg_in = keras.Input(shape=emg_shape, name='baseline_emg_input')

    x = layers.Conv1D(64,  kernel_size=5, padding='same', activation='relu')(emg_in)
    x = layers.BatchNormalization()(x)
    x = layers.Conv1D(128, kernel_size=5, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=4)(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Conv1D(128, kernel_size=3, padding='same', activation='relu')(x)
    x = layers.MaxPooling1D(pool_size=4)(x)

    lstm_out = layers.LSTM(LSTM_UNITS, return_sequences=False, dropout=0.3,
                            recurrent_dropout=0.1, name='baseline_lstm')(x)
    z   = layers.Dense(64, activation='relu')(lstm_out)
    z   = layers.Dropout(0.3)(z)
    out = layers.Dense(n_classes, activation='softmax', name='baseline_output')(z)

    model = keras.Model(inputs=emg_in, outputs=out, name='Baseline_EMG_Only')
    return model


def count_params(model):
    return f"{model.count_params():,} parameters"
