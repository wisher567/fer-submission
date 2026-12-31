# FER2013 Real-Time Facial Expression Recognition App

PyTorch + OpenCV application implementing:

- **Task 1**: FER2013 data pipeline, class distribution analysis, preprocessing, and baseline CNN.
- **Task 2**: Controlled ablation study comparing 5 individual improvement strategies plus a combined candidate against the baseline on the exact same stratified validation split.
- **Task 3**: Real-time webcam facial expression recognition with Haar Cascade face detection, EMA probability smoothing, probability bar panel, screenshot capture, and MP4 video recording.

> **Disclaimer**: Predictions represent classifications of *visible facial expressions* only, not definitive assessments of a person's internal emotional state.

## Project Structure

```text
fer_project/
├── data/                         # Place FER2013 train/ and test/ folders here
├── src/fer/
│   ├── config.py                 # ModelConfig, ExperimentConfig, ABLATION_EXPERIMENTS
│   ├── data.py                   # Validation, stratified splits, RAM cache, dataloaders
│   ├── inference.py              # Low-light FaceDetector, TTA, smoother, predictor & HUD
│   ├── metrics.py                # Accuracy, macro/weighted P/R/F1, confusion matrix
│   ├── models.py                 # BaselineCNN, DeepFERCNN, and ResFERNet architectures
│   ├── seed.py                   # Reproducibility seeding and device selection
│   ├── trainer.py                # AMP training loop, checkpointing, ablation runner
│   ├── transforms.py             # Shared train/eval/serving preprocessing & auto-exposure
│   └── visualization.py          # Distribution, sample grid, curves, heatmaps, ablation charts
├── scripts/
│   ├── inspect_data.py           # Dataset EDA & class distribution plots
│   ├── train.py                  # Train baseline, single experiment, or full ablation suite
│   ├── evaluate.py               # Evaluate checkpoint(s) on val or held-out test set
│   ├── webcam_app.py             # Live webcam / video / single-image inference app
│   └── package_submission.py     # Build clean submission ZIP archive
├── tests/                        # Pytest unit and integration test suite
├── requirements.txt              # Standard pip dependencies
└── pyproject.toml
```

## 1. Environment Setup

### Option A: Standard `pip` + `venv` (Any Machine)

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
# Optional for NVIDIA GPU: install CUDA PyTorch first from https://download.pytorch.org/whl/cu126
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install -e .
```

### Option B: Fast CUDA Setup via `uv`

```powershell
# Create Python 3.12 virtual environment
uv venv --python 3.12 .venv

# Install CUDA PyTorch (adjust cu126 if needed for your driver)
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu126

# Install remaining dependencies and editable package + dev tools
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"

# Verify GPU
.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 2. Place the FER2013 Dataset

Extract the provided DLE FER2013 archive so `train/` and `test/` sit directly inside `data/`:

```text
data/
├── train/
│   ├── angry/
│   ├── disgust/
│   ├── fear/
│   ├── happy/
│   ├── neutral/
│   ├── sad/
│   └── surprise/
└── test/
    ├── angry/
    ├── disgust/
    ├── fear/
    ├── happy/
    ├── neutral/
    ├── sad/
    └── surprise/
```

The `test/` folder is kept strictly separate from training, validation, and model selection.

## 3. Running Tasks 1–3

### Task 1: Inspect Data & Train Baseline CNN

```powershell
# Validate dataset, create persistent stratified train/val split, and save EDA charts
.venv\Scripts\python.exe scripts\inspect_data.py --data-dir data --output-dir outputs

# Train baseline 3-block CNN (35 epochs, seed 42)
.venv\Scripts\python.exe scripts\train.py --data-dir data --output-dir outputs --exp baseline
```

### Task 2: Controlled Ablation Study

Runs `baseline` plus 5 isolated improvement strategies and a combined candidate on the exact same validation split (`outputs/splits.json`):

| Experiment | Description |
| --- | --- |
| `baseline` | 3-block CNN (32-64-128), no BN, no dropout, Adam (1e-3), unweighted CE |
| `exp1_deeper_cnn` | Deeper 4-block double-conv CNN (32-64-128-256) with `AdaptiveAvgPool2d` |
| `exp2_regularization` | Baseline + BatchNorm + Dropout (0.5) + AdamW weight decay (1e-4) |
| `exp3_augmentation` | Baseline + train-only flip, rotation, affine, and random erasing |
| `exp4_class_imbalance` | Baseline + `sqrt_balanced` class weights in `CrossEntropyLoss` |
| `exp5_lr_scheduler` | Baseline + AdamW (1e-4) + `CosineAnnealingLR` |
| `exp6_combined` | 4-block DeepFERCNN (64-128-256-512) + BN + Dropout (0.4) + Aug + Weights + AdamW + CosineLR + Label Smoothing (0.05) |
| `exp7_resnet_fer` | 4-stage `ResFERNet` (64-128-256-512) + `RandomResizedCrop`/`ColorJitter`/Flip/Rotate/Erasing + Weights + SGD Nesterov + CosineLR + Label Smoothing (0.05) |

```powershell
# Run full ablation suite and copy the winning model to outputs/checkpoints/best_model.pt
.venv\Scripts\python.exe scripts\train.py --data-dir data --output-dir outputs --all

# Evaluate best model vs baseline on the held-out test set
.venv\Scripts\python.exe scripts\evaluate.py --checkpoint outputs\checkpoints\best_model.pt --data-dir data --split test --compare-baseline
```

### Task 3: Real-Time Webcam Application

```powershell
# Live webcam feed (default source 0)
.venv\Scripts\python.exe scripts\webcam_app.py --checkpoint outputs\checkpoints\best_model.pt --source 0

# Test on a single image
.venv\Scripts\python.exe scripts\webcam_app.py --checkpoint outputs\checkpoints\best_model.pt --image path\to\face.jpg

# Test on a recorded video file and save annotated MP4
.venv\Scripts\python.exe scripts\webcam_app.py --checkpoint outputs\checkpoints\best_model.pt --source demo.mp4 --save-output outputs\recordings\annotated.mp4
```

**Interactive hotkeys (live window):**

| Key | Action |
| --- | --- |
| `q` or `ESC` | Quit |
| `s` | Toggle EMA probability smoothing (with drop-frame grace period) |
| `t` | Toggle horizontal-flip test-time augmentation (TTA) |
| `l` | Toggle low-light auto-exposure normalization |
| `b` | Calibrate/clear resting neutral-face baseline (15 frames) |
| `p` | Toggle 7-class probability bar panel |
| `v` | Toggle 48×48 grayscale CNN input preview thumbnail |
| `c` | Save PNG screenshot to `outputs/captures/` |
| `r` | Start/stop MP4 recording to `outputs/recordings/` |

## 4. Packaging Source Code for Submission

```powershell
# Source code ZIP only
.venv\Scripts\python.exe scripts\package_submission.py --output fer_submission.zip

# Include trained best_model.pt weights inside the ZIP
.venv\Scripts\python.exe scripts\package_submission.py --output fer_submission.zip --include-weights
```

## 5. Running Tests & Linting

```powershell
.venv\Scripts\python.exe -m pytest -v --cov=fer --cov-report=term-missing
.venv\Scripts\python.exe -m ruff check src scripts tests
```
