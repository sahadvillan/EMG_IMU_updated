# EMG-Only Knowledge Distillation

## Overview

This folder is a **self-contained experiment** that tests the following hypothesis:

> *Can an EMG-only model, trained using privileged information from an IMU sensor (via Knowledge Distillation), outperform an EMG-only model trained without that guidance?*

It is completely isolated from the main project notebook and does **not** modify any existing files.

---

## Theory: Why This Works

In the main multimodal model, the **IMU features are the top 6 most important predictors** (from the Random Forest feature importance analysis). This tells us that motion dynamics carry rich discriminative information that EMG alone doesn't easily reveal.

**Knowledge Distillation** is the strategy of:
1. Training a powerful "Teacher" model with access to both sensors (EMG + IMU).
2. Training a simpler "Student" model (EMG only) to not just predict the correct label, but also to **mimic the Teacher's internal representations** at the LSTM embedding layer.

The Student's loss function is:

```
total_loss = α × cross_entropy(predictions, true_labels)    # task loss
           + (1-α) × MSE(student_lstm_out, teacher_lstm_out) # distillation loss
```

With `α = 0.5` (equal weight). This forces the EMG-only model to organize its internal representations in a way that's consistent with having seen the IMU data, even though at inference time the IMU is not present.

---

## Files

| File | Purpose |
|---|---|
| `data_loader.py` | Loads the dataset, applies EMG/IMU preprocessing, returns train/test tensors |
| `models.py` | Defines Teacher (EMG+IMU), Student (EMG only), and Baseline (EMG only, no distill.) |
| `train_distillation.py` | Three-stage training script |
| `compare_results.py` | Generates comparison plots after training |

---

## How to Run

From inside the `EMG_Only_Distillation/` directory:

```bash
# Step 1: Install dependencies (only needed once, same as main project)
pip install numpy scipy scikit-learn tensorflow matplotlib seaborn tqdm

# Step 2: Run the training pipeline (~20–40 min depending on hardware)
python train_distillation.py

# Step 3: Generate all comparison plots
python compare_results.py
```

---

## Expected Output

After `train_distillation.py`:

```
models/
  teacher_best.keras      ← Full multimodal model
  baseline_best.keras     ← EMG-only (standard training)
  student_best.keras      ← EMG-only (distillation training)

results/
  accuracy_summary.json   ← Numerical summary
```

After `compare_results.py`:

```
results/
  01_accuracy_comparison.png   ← Bar chart: Teacher vs Baseline vs Student
  02_distillation_gain.png     ← How much of the IMU advantage was recovered?
  03_confusion_matrices.png    ← Baseline vs Student side-by-side
  04_tsne_embeddings.png       ← t-SNE: Do their LSTM spaces look similar?
```

---

## Key Tunable Parameters (`train_distillation.py`)

| Parameter | Default | Meaning |
|---|---|---|
| `ALPHA` | `0.5` | Balance between task loss and distillation loss |
| `EPOCHS` | `100` | Max epochs per model (early stopping applies) |
| `BATCH_SIZE` | `32` | Mini-batch size |
| `LR` | `1e-3` | Learning rate |
| `PATIENCE` | `20` | Early stopping patience |

---

## Interpreting Results

| Scenario | Interpretation |
|---|---|
| Student ≈ Baseline | The EMG data alone doesn't encode enough motion information for distillation to work |
| Student > Baseline | ✅ Distillation transferred IMU knowledge into the EMG model |
| Student ≈ Teacher | The motion information was **fully encoded** in the EMG patterns — no IMU needed |
| t-SNE clusters match | The Student's internal representations now "look like" the Teacher's |
