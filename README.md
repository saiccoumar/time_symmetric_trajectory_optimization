# Setup and Usage Guide

## Quick Start

```bash
# 1. Create and activate environment
conda env create -f environment.yml
conda activate metric

# 2. Train baseline model (10000 steps on U-maze)
python main.py --map maps/u.png --epochs 10000

# 3. Run inference on trained model
python main.py --load checkpoints/model_weights_*.pth --infer

# 4. Run headless inference (save frames instead of opening windows)
python main.py --load checkpoints/model_weights_*.pth --infer --headless
```

## TrainingCommands

### Basic Training

```bash
# Default settings (FullSize model, 20-dim embedding)
python main.py --map maps/u.png

# Custom settings
python main.py \
  --map maps/big_maze.png \
  --epochs 5000 \
  --emb_size 30 \
  --batch 256 \
  --lr 1e-3 \
  --model FullSize \
  --vis 30sec \
  --save_every 5min
```

### Resume Training

```bash
python main.py --load good_runs/large_maze_800_steps_good.pth
```

### Run Baseline Comparison Experiment

```bash
# Run on multiple maps for baseline comparison
for maze in maps/u.png maps/small_maze.png maps/circle.png; do
    echo "Training on $(basename $maze)"
    python main.py \
        --map $maze \
        --epochs 2000 \
        --emb_size 20 \
        --model FullSize \
        --save_folder checkpoints/baseline_$(basename $maze .png) &
done
wait
echo "Baseline training complete"
```

## Evaluation and Testing

### Run Inference

```bash
# After training or loading pre-trained model
python main.py --load checkpoints/model_weights_*.pth --infer

# Headless mode for SSH/servers (writes PNGs to inference_frames/)
python main.py --load checkpoints/model_weights_*.pth --infer --headless

# Headless inference with custom output and frame count
python main.py --load checkpoints/model_weights_*.pth --infer --headless --infer_steps 300 --infer_outdir runs/infer_demo
# Prints per-step inference loss and writes runs/infer_demo/inference.gif when complete

# Or use pre-trained baseline
python main.py --load good_runs/large_maze_800_steps_good.pth --infer
```

### Test on Custom Map

```bash
# Place your maze.png in the maps/ directory
python main.py --map maps/maze.png --epochs 500

# Test a specific checkpoint
python main.py --load checkpoints/model_weights_Apr26_13.16.36_steps1000.pth --infer
```

### Monitoring Training

```bash
# Start TensorBoard in separate terminal
tensorboard --logdir runs

# View training metrics at http://localhost:6006
```

### Evaluate Model Quality

```bash
# Visual inspection mode (continuously updates)
python main.py --load checkpoints/model_weights_*.pth --infer

# The visualization shows:
# - 2D projection: travel time contours from random start point
# - 3D projection (if emb_size <= 3): 3D embedding space
```

## Common Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| --map | maps/maze.png | Input maze image |
| --epochs | 10000 | Number of training steps |
| --load | None | Load checkpoint from .pth |
| --lr | 1e-3 | Learning rate |
| --batch | 128 | Batch size |
| --emb_size | 20 | Embedding dimension |
| --model | FullSize | Model class (FullSize/SmallSize/MiniSize) |
| --freqs | 7 | Number of Fourier frequencies |
| --vis | 20sec | Visualization frequency ("never" to disable) |
| --infer | False | Inference mode (no training) |
| --headless | False | Save inference frames to disk instead of opening windows |
| --infer_steps | 200 | Number of frames to render in headless mode |
| --infer_outdir | inference_frames | Output folder for headless inference frames |

## Example Workflows

### Full Experiment Pipeline

```bash
# Terminal 1: Activate and train
conda activate metric
python main.py --map maps/u.png --epochs 10000 --emb_size 20 --model FullSize

# Terminal 2: Monitor progress
tensorboard --logdir runs

# Terminal 3: Test after training
python main.py --load checkpoints/model_weights_*.pth --infer
```

### Ablation Study

```bash
# Test different embedding dimensions
for emb in 10 20 30; do
    python main.py --map maps/u.png --epochs 2000 --emb_size $emb --model MiniSize
done

# Test different model sizes
for model in MiniSize SmallSize FullSize; do
    python main.py --map maps/u.png --epochs 2000 --model $model --emb_size 20
done
```

### Reproduce Good Run

```bash
# Load pre-trained model from good_runs
python main.py --load good_runs/large_maze_800_steps_good.pth --infer
```

## Troubleshooting

### GPU Memory Issues

```bash
# Reduce batch size
python main.py --batch 64

# Reduce embedding dimension
python main.py --emb_size 10
```

### Convergence Problems

```bash
# Increase Fourier frequencies for more detail
python main.py --freqs 10

# Use larger model
python main.py --model FullSize

# Increase epochs
python main.py --epochs 20000
```

### Visualization Not Displaying

```bash
# Disable visualization to run headless
python main.py --vis never --epochs 1000

# Or use display forwarding
export DISPLAY=:0
python main.py
```

## Reproducible Baseline Setup

For reproducible experiments, use:

```bash
# Set random seed (if implemented in code)
export PYTHONHASHSEED=42

# Run standardized baseline
python main.py \
    --map maps/u.png \
    --epochs 10000 \
    --emb_size 20 \
    --batch 128 \
    --model FullSize \
    --freqs 7 \
    --lr 1e-3 \
    --weight_decay 5 \
    --vis never \
    --save_every 60sec

# Save arguments for reproducibility
# (arguments automatically saved to checkpoints/*.args)
```

## Expected Outputs

- **Checkpoints**: `checkpoints/model_weights_<timestamp>_steps<N>.pth`
- **Arguments**: `checkpoints/model_weights_<timestamp>_steps<N>.args` (JSON)
- **TensorBoard logs**: `runs/<timestamp>/`
- **Visualizations**: Window displays (2D/3D projections)

## Next Steps

After establishing baseline:

1. Modify `main.py` to implement time-aware embedding
2. Update `models.py` with causal transformer architecture
3. Modify `datasets.py` to include time information
4. Update training loop in `main.py` with new loss functions
5. Compare results to baseline using same evaluation metrics
