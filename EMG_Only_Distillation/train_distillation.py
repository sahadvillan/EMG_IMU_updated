"""
train_distillation.py
=====================
Full training pipeline for the Knowledge Distillation experiment.

Stage 1  ──  Train Teacher (EMG + IMU)  to convergence.
Stage 2  ──  Train Baseline (EMG only, no distillation) as a reference.
Stage 3  ──  Train Student (EMG only + distillation loss) using the frozen Teacher.

Loss function for the Student:
    total_loss = α × task_loss + (1-α) × distill_loss

    where:
        task_loss    = categorical cross-entropy  (Student vs. true labels)
        distill_loss = MSE                        (Student LSTM projection vs. Teacher LSTM embedding)
        α            = ALPHA  (0.5 by default — equal weight)

Saved models:
    models/teacher_best.keras
    models/baseline_best.keras
    models/student_best.keras
    results/accuracy_summary.json
"""

import numpy as np
import json
import os
import tensorflow as tf
from tensorflow import keras
from pathlib import Path

from data_loader import build_datasets
from models import build_teacher, build_student, build_emg_baseline, count_params

# ──────────────────────────────────────────────
# Hyperparameters
# ──────────────────────────────────────────────
ALPHA       = 0.5    # Weight balance: task loss vs distillation loss
EPOCHS      = 100
BATCH_SIZE  = 32
LR          = 1e-3
PATIENCE    = 20

MODELS_DIR  = Path(__file__).parent / "models"
RESULTS_DIR = Path(__file__).parent / "results"
MODELS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)


# ──────────────────────────────────────────────
# Shared Callbacks Factory
# ──────────────────────────────────────────────
def make_callbacks(checkpoint_path, monitor='val_accuracy'):
    return [
        keras.callbacks.EarlyStopping(
            monitor=monitor, patience=PATIENCE,
            restore_best_weights=True, verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=8,
            min_lr=1e-6, verbose=1
        ),
        keras.callbacks.ModelCheckpoint(
            str(checkpoint_path),
            save_best_only=True, monitor=monitor, verbose=0
        ),
    ]


# ──────────────────────────────────────────────
# Stage 1: Train Teacher
# ──────────────────────────────────────────────
def train_teacher(data):
    print("\n" + "="*60)
    print("  STAGE 1 — Training TEACHER (EMG + IMU)")
    print("="*60)

    teacher_full, teacher_feat = build_teacher(n_classes=data['n_classes'])
    print(f"  Teacher params: {count_params(teacher_full)}")

    teacher_full.compile(
        optimizer=keras.optimizers.Adam(LR),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    teacher_full.fit(
        [data['X_emg_tr'], data['X_imu_tr']], data['y_tr_cat'],
        validation_split=0.15,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=make_callbacks(MODELS_DIR / 'teacher_best.keras'),
        verbose=1
    )

    _, teacher_acc = teacher_full.evaluate(
        [data['X_emg_te'], data['X_imu_te']], data['y_te_cat'], verbose=0
    )
    print(f"\n  [OK] Teacher Test Accuracy: {teacher_acc*100:.2f}%")

    # Rebuild feature model from the trained teacher weights
    teacher_feat.set_weights(
        [w for layer in teacher_full.layers for w in layer.get_weights()
         if any(l.name == layer.name for l in teacher_feat.layers)]
    )
    # Simpler: reload the saved weights into a fresh pair of models
    teacher_full_saved, teacher_feat_saved = build_teacher(n_classes=data['n_classes'])
    teacher_full_saved.load_weights(str(MODELS_DIR / 'teacher_best.keras'))

    # Sync weights from teacher_full_saved to teacher_feat_saved
    # (they share the same layer names; Keras handles this automatically)
    teacher_feat_saved = keras.Model(
        inputs=teacher_full_saved.input,
        outputs=teacher_full_saved.get_layer('teacher_lstm').output,
        name='Teacher_LSTM_Embedding'
    )
    teacher_feat_saved.trainable = False   # Freeze teacher

    return teacher_full_saved, teacher_feat_saved, teacher_acc


# ──────────────────────────────────────────────
# Stage 2: Train Baseline EMG-only (no distillation)
# ──────────────────────────────────────────────
def train_baseline(data):
    print("\n" + "="*60)
    print("  STAGE 2 — Training BASELINE (EMG-only, no distillation)")
    print("="*60)

    baseline = build_emg_baseline(n_classes=data['n_classes'])
    print(f"  Baseline params: {count_params(baseline)}")

    baseline.compile(
        optimizer=keras.optimizers.Adam(LR),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    baseline.fit(
        data['X_emg_tr'], data['y_tr_cat'],
        validation_split=0.15,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=make_callbacks(MODELS_DIR / 'baseline_best.keras'),
        verbose=1
    )

    _, baseline_acc = baseline.evaluate(data['X_emg_te'], data['y_te_cat'], verbose=0)
    print(f"\n  [OK] Baseline EMG-only Test Accuracy: {baseline_acc*100:.2f}%")
    return baseline, baseline_acc


# ──────────────────────────────────────────────
# Stage 3: Train Student (EMG + Distillation)
# ──────────────────────────────────────────────
class DistillationTrainer(keras.Model):
    """
    Custom Keras training loop that combines:
        task_loss    = cross-entropy (Student predictions vs. true labels)
        distill_loss = MSE (Student LSTM projection vs. Teacher LSTM embedding)
    total = ALPHA * task_loss + (1-ALPHA) * distill_loss
    """
    def __init__(self, student_full, teacher_feat, alpha=0.5):
        super().__init__()
        self.student      = student_full
        self.teacher_feat = teacher_feat
        self.alpha        = alpha

        self.task_loss_fn    = keras.losses.CategoricalCrossentropy()
        self.distill_loss_fn = keras.losses.MeanSquaredError()
        self.acc_metric      = keras.metrics.CategoricalAccuracy(name='accuracy')
        self.task_loss_metric    = keras.metrics.Mean(name='task_loss')
        self.distill_loss_metric = keras.metrics.Mean(name='distill_loss')
        self.total_loss_metric   = keras.metrics.Mean(name='total_loss')

    def call(self, inputs, training=False):
        return self.student(inputs, training=training)

    def train_step(self, data):
        X_emg, (y_true, X_imu) = data

        # Teacher soft targets (no gradient through teacher)
        teacher_emb = self.teacher_feat([X_emg, X_imu], training=False)

        with tf.GradientTape() as tape:
            y_pred, student_proj = self.student(X_emg, training=True)
            task_loss    = self.task_loss_fn(y_true, y_pred)
            distill_loss = self.distill_loss_fn(teacher_emb, student_proj)
            total_loss   = self.alpha * task_loss + (1 - self.alpha) * distill_loss

        grads = tape.gradient(total_loss, self.student.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.student.trainable_variables))

        self.acc_metric.update_state(y_true, y_pred)
        self.task_loss_metric.update_state(task_loss)
        self.distill_loss_metric.update_state(distill_loss)
        self.total_loss_metric.update_state(total_loss)

        return {m.name: m.result() for m in self.metrics}

    def test_step(self, data):
        X_emg, (y_true, X_imu) = data
        teacher_emb = self.teacher_feat([X_emg, X_imu], training=False)
        y_pred, student_proj = self.student(X_emg, training=False)
        task_loss    = self.task_loss_fn(y_true, y_pred)
        distill_loss = self.distill_loss_fn(teacher_emb, student_proj)
        total_loss   = self.alpha * task_loss + (1 - self.alpha) * distill_loss

        self.acc_metric.update_state(y_true, y_pred)
        self.task_loss_metric.update_state(task_loss)
        self.distill_loss_metric.update_state(distill_loss)
        self.total_loss_metric.update_state(total_loss)
        return {m.name: m.result() for m in self.metrics}

    @property
    def metrics(self):
        return [self.acc_metric, self.task_loss_metric,
                self.distill_loss_metric, self.total_loss_metric]


def train_student(data, teacher_feat):
    print("\n" + "="*60)
    print("  STAGE 3 — Training STUDENT (EMG-only + Distillation)")
    print(f"            alpha={ALPHA}  (task={ALPHA}, distill={1-ALPHA})")
    print("="*60)

    student_full, student_infer = build_student(n_classes=data['n_classes'])
    print(f"  Student params: {count_params(student_full)}")

    distiller = DistillationTrainer(student_full, teacher_feat, alpha=ALPHA)
    distiller.compile(optimizer=keras.optimizers.Adam(LR))

    # Package validation data as (X_emg, (y_cat, X_imu)) tuples
    val_size = int(0.15 * len(data['X_emg_tr']))
    X_emg_val = data['X_emg_tr'][-val_size:]
    X_imu_val = data['X_imu_tr'][-val_size:]
    y_val     = data['y_tr_cat'][-val_size:]
    X_emg_fit = data['X_emg_tr'][:-val_size]
    X_imu_fit = data['X_imu_tr'][:-val_size]
    y_fit     = data['y_tr_cat'][:-val_size]

    train_ds = tf.data.Dataset.from_tensor_slices(
        (X_emg_fit, (y_fit, X_imu_fit))
    ).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

    val_ds = tf.data.Dataset.from_tensor_slices(
        (X_emg_val, (y_val, X_imu_val))
    ).batch(BATCH_SIZE)

    best_val_acc = 0.0
    patience_counter = 0
    history = {'accuracy': [], 'val_accuracy': [],
               'task_loss': [], 'distill_loss': []}

    for epoch in range(EPOCHS):
        train_metrics = distiller.fit(train_ds, epochs=1, verbose=0)
        val_metrics   = distiller.evaluate(val_ds, verbose=0, return_dict=True)

        tr_acc   = train_metrics.history['accuracy'][0]
        val_acc  = val_metrics.get('accuracy', 0.0)
        t_loss   = train_metrics.history['task_loss'][0]
        d_loss   = train_metrics.history['distill_loss'][0]

        history['accuracy'].append(tr_acc)
        history['val_accuracy'].append(val_acc)
        history['task_loss'].append(t_loss)
        history['distill_loss'].append(d_loss)

        print(f"  Epoch {epoch+1:3d}/{EPOCHS}  "
              f"acc={tr_acc:.4f}  val_acc={val_acc:.4f}  "
              f"task_loss={t_loss:.4f}  distill_loss={d_loss:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            student_full.save(str(MODELS_DIR / 'student_best.keras'))
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"  Early stopping at epoch {epoch+1}.")
                break

    # Evaluate on test set using inference model
    student_full.load_weights(str(MODELS_DIR / 'student_best.keras'))
    student_infer_weights = keras.Model(
        inputs=student_full.input,
        outputs=student_full.get_layer('student_output').output,
        name='Student_Inference'
    )
    student_infer_weights.compile(
        optimizer=keras.optimizers.Adam(LR),
        loss='categorical_crossentropy', metrics=['accuracy']
    )
    _, student_acc = student_infer_weights.evaluate(
        data['X_emg_te'], data['y_te_cat'], verbose=0
    )
    print(f"\n  [OK] Student (Distilled) Test Accuracy: {student_acc*100:.2f}%")
    return student_infer_weights, student_acc, history


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
def load_teacher_feat(data):
    """Load the pre-trained teacher and return the frozen feature extractor."""
    teacher_full, _ = build_teacher(n_classes=data['n_classes'])
    teacher_full.load_weights(str(MODELS_DIR / 'teacher_best.keras'))
    teacher_full.compile(optimizer=keras.optimizers.Adam(LR),
                         loss='categorical_crossentropy', metrics=['accuracy'])
    _, teacher_acc = teacher_full.evaluate(
        [data['X_emg_te'], data['X_imu_te']], data['y_te_cat'], verbose=0
    )
    print(f"  [OK] Teacher loaded from disk. Test Accuracy: {teacher_acc*100:.2f}%")
    teacher_feat = keras.Model(
        inputs=teacher_full.input,
        outputs=teacher_full.get_layer('teacher_lstm').output,
        name='Teacher_LSTM_Embedding'
    )
    teacher_feat.trainable = False
    return teacher_full, teacher_feat, teacher_acc


def load_baseline_acc(data):
    """Load the pre-trained baseline and evaluate it."""
    baseline = build_emg_baseline(n_classes=data['n_classes'])
    baseline.compile(optimizer=keras.optimizers.Adam(LR),
                     loss='categorical_crossentropy', metrics=['accuracy'])
    baseline.load_weights(str(MODELS_DIR / 'baseline_best.keras'))
    _, baseline_acc = baseline.evaluate(data['X_emg_te'], data['y_te_cat'], verbose=0)
    print(f"  [OK] Baseline loaded from disk. Test Accuracy: {baseline_acc*100:.2f}%")
    return baseline, baseline_acc


def main():
    print("\n[EXPERIMENT] EMG-Only Knowledge Distillation")
    print("    Teacher (EMG+IMU) -> teaches -> Student (EMG only)\n")

    data = build_datasets()

    teacher_ckpt  = MODELS_DIR / 'teacher_best.keras'
    baseline_ckpt = MODELS_DIR / 'baseline_best.keras'

    # Reuse already-trained models if they exist, otherwise train from scratch
    if teacher_ckpt.exists():
        print("\n[SKIP] Stage 1 - Teacher already trained. Loading from disk.")
        teacher_model, teacher_feat, teacher_acc = load_teacher_feat(data)
    else:
        teacher_model, teacher_feat, teacher_acc = train_teacher(data)

    if baseline_ckpt.exists():
        print("[SKIP] Stage 2 - Baseline already trained. Loading from disk.")
        baseline_model, baseline_acc = load_baseline_acc(data)
    else:
        baseline_model, baseline_acc = train_baseline(data)

    # Stage 3 always runs (the main experiment)
    student_model, student_acc, history = train_student(data, teacher_feat)

    summary = {
        "teacher_accuracy":  round(teacher_acc  * 100, 2),
        "baseline_accuracy": round(baseline_acc * 100, 2),
        "student_accuracy":  round(student_acc  * 100, 2),
        "distillation_gain": round((student_acc - baseline_acc) * 100, 2),
        "alpha": ALPHA,
    }
    with open(RESULTS_DIR / 'accuracy_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print("\n" + "="*60)
    print("  FINAL RESULTS")
    print("="*60)
    print(f"  Teacher   (EMG + IMU)              : {summary['teacher_accuracy']:.2f}%")
    print(f"  Baseline  (EMG only, no distill.)  : {summary['baseline_accuracy']:.2f}%")
    print(f"  Student   (EMG only + distill.)    : {summary['student_accuracy']:.2f}%")
    print(f"  Distillation Gain                  : +{summary['distillation_gain']:.2f}%")
    print("="*60)
    print("\n  Run compare_results.py to generate comparison plots.\n")
    print(f"  [OK] Results saved to results/accuracy_summary.json")
    return summary, history


if __name__ == '__main__':
    main()
