# Installation Guide

## Step 1: Create Conda Environment

```bash
cd /home/sadmin/Work/metric
conda env create -f environment.yml
```

## Step 2: Activate the Environment

```bash
conda activate metric
```

Verify installation:
```bash
python --version  # Should show Python 3.11.x
conda info --envs
```

## Step 3: Install Additional Dependencies

```bash
pip install -r requirements.txt
```

If you don't have `requirements.txt`, install manually:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install numpy scipy scikit-fmm pillow matplotlib open3d
pip install tensorboard
```

## Step 4: Verify Dependencies

```bash
python -c "import torch; print('PyTorch:', torch.__version__)"
python -c "import skfmm; print('scikit-fmm available')"
python -c "import open3d; print('Open3D available')"
```

## Project Structure

```
metric/
├── environment.yml          # Conda environment definition
├── requirements.txt         # pip dependencies (optional)
├── main.py                  # Training script
├── models.py                # Network architectures
├── datasets.py              # Data generation
├── utils.py                 # Utilities
├── maps/                    # Maze images
│   ├── u.png
│   ├── big_maze.png
│   ├── circle.png
│   ├── curly.png
│   └── small_maze.png
├── checkpoints/             # Model checkpoints (created during training)
├── runs/                    # TensorBoard logs
├── good_runs/               # Pre-trained models
└── INSTALL.md               # This file
