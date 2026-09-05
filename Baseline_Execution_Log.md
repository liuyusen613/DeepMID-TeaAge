# Baseline Execution Log — DeepMID Training Pipeline Test

**Date:** 2026-05-04
**Environment:** Windows 11, TensorFlow 2.21.0 (CPU-only), Python 3.13.2

---

## 1. Step-by-Step Execution Trace

### Step 0: Environment Verification
- Checked `aug/` directory → 3 pickle files exist from previous run (train: ~10GB, valid: ~2.6GB, test: ~2.6GB)
- Verified `data/plant_flavors/` (13 samples) and `data/known_formulated_flavors/` (16 samples)
- Confirmed GPU unavailable: TF 2.21 on native Windows doesn't support GPU; CPU-only training
- Installed missing packages: `scikit-learn`, `tqdm`

### Step 1: Code Compatibility Hotfixes (DeepMID.py)
Modified `d:\DeepMID-main\DeepMID.py`:

| Line | Change | Reason |
|------|--------|--------|
| 6-13 | `tf.config.experimental.*` → try/except with `tf.config.*` fallback | TF 2.11+ deprecated `experimental` namespace |
| 34 | Removed `input_shape=input_x.get_shape()` from Conv1D | Keras 3: `KerasTensor` has no `.get_shape()` method |
| 52-56 | `get_output_shape_for` → `compute_output_shape`; added `super().build(input_shape)` | Keras 3 requires `compute_output_shape` |
| 115 | `tf.expand_dims(conv_merge, -1)` → `layers.Reshape((H, W, 1))` | Keras 3: TF ops can't be used directly on KerasTensors |
| 118 | `tf.keras.layers.Conv2D` → `layers.Conv2D` | Consistency with module imports |
| 128 | Learning rate passed as `lr` parameter instead of hardcoded 0.0001 | Bug fix: `lr` parameter was accepted but not used |
| 131-132 | Added `steps_per_epoch` parameter to `train_DeepMID()` | For quick verification |
| 219 | `model_save_path` changed to relative path `model/model_1/` | Portability |
| 222 | `bTrain = True` | Enable training mode |
| 234 | `steps_per_epoch=100` added; epochs=15 | Scale control |

### Step 2: Launch Training
```bash
python DeepMID.py
```
- Model architecture: 9 Conv1D layers (1 base + 8 extra) → SPP → Dense(100) → Dense(1)
- Input: (40000, 32724) spectra, dual-channel (R, S)
- Batch size: 8, Steps per epoch: 100 (800 samples/epoch)
- Epochs: 15 (planned), only 3 completed before early termination

### Step 3: Early Termination
Training stopped after Epoch 3. Model showed zero learning signal.

---

## 2. Code Change Checklist

### `DeepMID.py` modifications:
1. **GPU config compatibility** — `experimental.list_physical_devices` → try/except
2. **KerasTensor compatibility** — removed `.get_shape()`, replaced `tf.expand_dims` with `Reshape`
3. **Keras 3 SPP layer** — `get_output_shape_for` → `compute_output_shape`, `super().build()`
4. **Unused `lr` parameter** — now passed to optimizer
5. **`steps_per_epoch`** — added to `train_DeepMID()` signature and call
6. **`bTrain = True`** — enabled training
7. **Path fix** — `model_save_path` relative instead of absolute D:\

### Files NOT modified:
- `readBruker.py` — no changes needed
- `augment.py` — pickle files already existed, not regenerated
- `airPLS.py` — no changes needed

---

## 3. Training Results Snapshot

### Epoch 1
| Metric | Start | End |
|--------|-------|-----|
| Training accuracy | 0.6250 | 0.4993 |
| Training loss | 0.6867 | 0.7160 |
| **Validation accuracy** | — | **0.5000** |
| **Validation loss** | — | **0.6932** |
| Duration | — | 157s |

### Epoch 2
| Metric | Start | End |
|--------|-------|-----|
| Training accuracy | 0.8750 | 0.5010 |
| Training loss | 0.6919 | 0.6932 |
| **Validation accuracy** | — | **0.5000** |
| **Validation loss** | — | **0.6933** |
| Duration | — | 120s |

### Epoch 3 (partial)
| Metric | Trend |
|--------|-------|
| Training accuracy | 0.7500 → trending toward 0.50 |
| Training loss | ~0.685 → trending toward 0.693 |

### Analysis
- **val_loss = 0.6932** ≡ ln(2) = theoretical baseline for random binary classifier
- **val_accuracy = 0.5000** = exactly random chance
- Model parameters are NOT updating meaningfully
- Root causes likely: (a) `steps_per_epoch=100` samples only 2% of training data per epoch, (b) 9-layer Conv1D too deep for NMR signal at this resolution, (c) learning rate 0.001 may be too high causing training loss oscillation

---

## 4. Environment Notes

| Parameter | Value |
|-----------|-------|
| CPU | Intel (SSE3/SSE4.1/SSE4.2/AVX/AVX2/FMA supported but not compiled) |
| GPU | None (TF ≥2.11 on native Windows unsupported) |
| RAM usage | ~12-15 GB (10GB pickle loaded + model memory) |
| Step time | ~310-350 ms/step (CPU) |
| Epoch time | ~120-157s (100 steps) |
| TF version | 2.21.0 |
| Keras backend | Keras 3 (integrated) |
| oneDNN | Enabled (warning noted) |

---

## 5. Recommendations for Next Iteration

1. **Remove `steps_per_epoch`** or increase significantly — 100 steps is insufficient for 40K samples
2. **Reduce model depth** — 9 Conv1D layers is very deep; try 2-4 layers
3. **Lower learning rate** — 0.001 may cause instability; try 0.0001
4. **Generate smaller aug files** — 40K samples × 32724 points = prohibitively large for CPU
5. **Consider WSL2** — for GPU acceleration via CUDA
6. **Verify data integrity** — ensure `aug/` pickle files are not corrupted from previous training
