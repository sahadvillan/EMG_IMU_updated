"""
compare_results.py
==================
Generates visual comparison plots after train_distillation.py has completed.

Reads:
    results/accuracy_summary.json
    models/student_best.keras
    models/baseline_best.keras
    models/teacher_best.keras

Produces:
    results/01_accuracy_comparison.png   — Bar chart: Teacher vs Baseline vs Student
    results/02_distillation_gain.png     — Gain visualization
    results/03_confusion_matrices.png    — Side-by-side confusion matrices
    results/04_feature_space_tsne.png    — t-SNE of Teacher vs Student LSTM embeddings
"""

import numpy as np
import json
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path
from sklearn.metrics import confusion_matrix
from sklearn.manifold import TSNE
import tensorflow as tf
from tensorflow import keras

from data_loader import build_datasets
from models import build_teacher, build_student, build_emg_baseline

RESULTS_DIR = Path(__file__).parent / "results"
MODELS_DIR  = Path(__file__).parent / "models"
RESULTS_DIR.mkdir(exist_ok=True)

plt.rcParams['figure.dpi'] = 130
plt.rcParams['font.size']  = 11
sns.set_style('whitegrid')


# ──────────────────────────────────────────────
# Load saved summary
# ──────────────────────────────────────────────
def load_summary():
    with open(RESULTS_DIR / 'accuracy_summary.json') as f:
        return json.load(f)


# ──────────────────────────────────────────────
# Plot 1: Accuracy Comparison Bar Chart
# ──────────────────────────────────────────────
def plot_accuracy_comparison(summary):
    labels = ['Teacher\n(EMG + IMU)', 'Baseline\n(EMG only)', 'Student\n(EMG + Distill.)']
    accs   = [summary['teacher_accuracy'], summary['baseline_accuracy'], summary['student_accuracy']]
    colors = ['#2196F3', '#FF5722', '#4CAF50']

    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.bar(labels, accs, color=colors, width=0.45, edgecolor='black', linewidth=0.8)

    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f'{acc:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=13)

    ax.set_ylim(0, 115)
    ax.set_ylabel('Test Accuracy (%)', fontsize=12)
    ax.set_title('Knowledge Distillation: Model Accuracy Comparison\n'
                 'EMG-only Student trained using Teacher (EMG+IMU) guidance',
                 fontsize=12, fontweight='bold')
    ax.axhline(summary['baseline_accuracy'], color='#FF5722', linestyle='--',
               alpha=0.5, linewidth=1.2, label=f"Baseline ({summary['baseline_accuracy']:.1f}%)")
    ax.axhline(summary['teacher_accuracy'], color='#2196F3', linestyle='--',
               alpha=0.5, linewidth=1.2, label=f"Teacher ({summary['teacher_accuracy']:.1f}%)")
    ax.legend(fontsize=10)
    ax.grid(axis='y', alpha=0.4)

    # Annotate the distillation gain arrow
    gain = summary['distillation_gain']
    if gain > 0:
        ax.annotate(
            f'+{gain:.1f}% gain\nfrom distillation',
            xy=(2, summary['student_accuracy']),
            xytext=(1.55, (summary['baseline_accuracy'] + summary['student_accuracy']) / 2),
            arrowprops=dict(arrowstyle='->', color='green', lw=1.8),
            fontsize=10, color='green', fontweight='bold'
        )

    plt.tight_layout()
    path = RESULTS_DIR / '01_accuracy_comparison.png'
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"  Saved -> {path}")


# ──────────────────────────────────────────────
# Plot 2: Distillation Gain Breakdown
# ──────────────────────────────────────────────
def plot_gain_breakdown(summary):
    teacher  = summary['teacher_accuracy']
    baseline = summary['baseline_accuracy']
    student  = summary['student_accuracy']

    gap_recovered    = student - baseline
    gap_remaining    = teacher - student
    total_imu_advantage = teacher - baseline

    fig, ax = plt.subplots(figsize=(9, 4))

    ax.barh(['Accuracy'], [baseline],          color='#FF5722', label=f'EMG Baseline ({baseline:.1f}%)')
    ax.barh(['Accuracy'], [gap_recovered],     color='#4CAF50', left=baseline,
            label=f'Distillation Gain (+{gap_recovered:.1f}%)')
    ax.barh(['Accuracy'], [gap_remaining],     color='#BBDEFB', left=student,
            label=f'Remaining IMU Advantage ({gap_remaining:.1f}%)')

    ax.set_xlim(0, 115)
    ax.set_xlabel('Test Accuracy (%)')
    ax.set_title('How much of the IMU advantage did distillation recover?', fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)

    if total_imu_advantage > 0:
        pct_recovered = gap_recovered / total_imu_advantage * 100
        ax.text(102, 0, f'{pct_recovered:.0f}%\nrecovered', ha='center', va='center',
                fontsize=11, fontweight='bold', color='#1B5E20')

    plt.tight_layout()
    path = RESULTS_DIR / '02_distillation_gain.png'
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"  Saved -> {path}")


# ──────────────────────────────────────────────
# Plot 3: Confusion Matrices (Baseline vs Student)
# ──────────────────────────────────────────────
def plot_confusion_matrices(data, summary):
    # Load models
    n_classes = data['n_classes']
    le        = data['le']

    print("  Loading saved models for confusion matrices...")

    baseline_model = build_emg_baseline(n_classes=n_classes)
    baseline_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    baseline_model.load_weights(str(MODELS_DIR / 'baseline_best.keras'))

    student_full, student_infer = build_student(n_classes=n_classes)
    student_full.load_weights(str(MODELS_DIR / 'student_best.keras'))
    student_infer = keras.Model(
        inputs=student_full.input,
        outputs=student_full.get_layer('student_output').output
    )

    y_pred_base   = np.argmax(baseline_model.predict(data['X_emg_te'], verbose=0), axis=1)
    y_pred_student= np.argmax(student_infer.predict(data['X_emg_te'],  verbose=0), axis=1)
    y_true        = data['y_te_seq']

    cm_base    = confusion_matrix(y_true, y_pred_base)
    cm_student = confusion_matrix(y_true, y_pred_student)

    fig, axes = plt.subplots(1, 2, figsize=(22, 9))
    for ax, cm, title, acc in zip(
        axes,
        [cm_base, cm_student],
        ['Baseline (EMG only)', 'Student (EMG + Distillation)'],
        [summary['baseline_accuracy'], summary['student_accuracy']]
    ):
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=le.classes_, yticklabels=le.classes_,
                    ax=ax, linewidths=0.3, annot_kws={'size': 7})
        ax.set_title(f'{title}  —  {acc:.1f}%', fontweight='bold', fontsize=13)
        ax.set_xlabel('Predicted'); ax.set_ylabel('True')

    plt.suptitle('Confusion Matrices: Baseline EMG vs Distilled EMG Student',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    path = RESULTS_DIR / '03_confusion_matrices.png'
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"  Saved -> {path}")


# ──────────────────────────────────────────────
# Plot 4: t-SNE Feature Space Comparison
# ──────────────────────────────────────────────
def plot_tsne_embeddings(data):
    """
    Visualise whether the Student's LSTM embedding space "looks like"
    the Teacher's embedding space after distillation.
    """
    n_classes = data['n_classes']

    print("  Computing t-SNE embeddings (this takes ~1-2 minutes)...")

    # Teacher LSTM embeddings
    teacher_full, _ = build_teacher(n_classes=n_classes)
    teacher_full.load_weights(str(MODELS_DIR / 'teacher_best.keras'))
    teacher_feat = keras.Model(
        inputs=teacher_full.input,
        outputs=teacher_full.get_layer('teacher_lstm').output
    )
    teacher_emb = teacher_feat.predict(
        [data['X_emg_te'], data['X_imu_te']], verbose=0
    )

    # Student LSTM embeddings (before projection head)
    student_full, _ = build_student(n_classes=n_classes)
    student_full.load_weights(str(MODELS_DIR / 'student_best.keras'))
    student_feat = keras.Model(
        inputs=student_full.input,
        outputs=student_full.get_layer('student_lstm').output
    )
    student_emb = student_feat.predict(data['X_emg_te'], verbose=0)

    y_true = data['y_te_seq']
    le     = data['le']

    # Compute t-SNE for both
    combined = np.concatenate([teacher_emb, student_emb], axis=0)
    tsne     = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000)
    proj     = tsne.fit_transform(combined)

    n_te = len(y_true)
    proj_teacher = proj[:n_te]
    proj_student = proj[n_te:]

    palette = plt.cm.get_cmap('tab20', n_classes)
    colors  = [palette(c) for c in y_true]

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for ax, proj_data, title in zip(
        axes, [proj_teacher, proj_student],
        ['Teacher LSTM Embedding (EMG + IMU)', 'Student LSTM Embedding (EMG only + Distill.)']
    ):
        scatter = ax.scatter(proj_data[:, 0], proj_data[:, 1], c=colors,
                              s=30, alpha=0.75, edgecolors='none')
        ax.set_title(title, fontweight='bold', fontsize=12)
        ax.set_xticks([]); ax.set_yticks([])
        ax.grid(False)

    plt.suptitle('t-SNE: Are the Student embeddings similar to the Teacher?\n'
                 'Similar clustering = distillation transferred IMU knowledge into EMG space',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    path = RESULTS_DIR / '04_tsne_embeddings.png'
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"  Saved -> {path}")


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
def main():
    print("\n[PLOTS]  Generating comparison plots...\n")

    summary = load_summary()
    print(f"  Loaded results: {summary}\n")

    data = build_datasets()

    print("-> Plot 1: Accuracy comparison")
    plot_accuracy_comparison(summary)

    print("-> Plot 2: Distillation gain breakdown")
    plot_gain_breakdown(summary)

    print("-> Plot 3: Confusion matrices")
    plot_confusion_matrices(data, summary)

    print("-> Plot 4: t-SNE feature space")
    plot_tsne_embeddings(data)

    print("\n[OK]  All plots saved to results/\n")


if __name__ == '__main__':
    main()
