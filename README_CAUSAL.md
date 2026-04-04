# Causal Embedding Implementation

This directory contains the implementation of a **causal trajectory embedding** approach that addresses the limitations of the original symmetric embedding baseline (0% planning success rate).

## Problem Statement

The baseline approach uses a symmetric embedding where `||f(start) - f(goal)|| = ||f(goal) - f(start)||`. This fails because:

1. Real trajectories are **time-parameterized** and **irreversible**
2. Travel time A→B ≠ travel time B→A in many systems
3. Simple linear interpolation doesn't produce valid trajectories
4. The learned metric field is not usable for gradient descent or CEM

## Solution: Causal Embedding

The causal embedding approach:
- **Time as dimension**: Explicitly models temporal progression
- **Causal architecture**: Transformer with causal masking ensures proper ordering
- **Supervised learning**: Uses ground truth trajectories for training
- **Directionality constraints**: Enforces forward time evolution

## Quick Start

### 1. Train Causal Model

```bash
python train_causal.py --map maps/u.png --epochs 10000
```

### 2. Evaluate

```bash
python test_causal.py --load checkpoints/causal_final.pth --num_goals 40
```

### 3. Compare to Baseline

```bash
# Original symmetric embedding
python test.py --load good_runs/large_maze_800_steps_good.pth --num_goals 40

# New causal embedding
python test_causal.py --load checkpoints/causal_final.pth --num_goals 40
```

## Directory Structure

```
metric/
├── causal_models.py        # Core causal embedding models
├── causal_datasets.py      # Data generation with time
├── train_causal.py         # Minimal training script
├── main_causal.py          # Training with visualization
├── test_causal.py          # Evaluation with GD/CEM
├── EVALUATION.md           # Detailed evaluation guide
├── IMPLEMENTATION_SUMMARY.md  # Implementation details
├── README_CAUSAL.md        # This file
├── ... (original files)
```

## Model Architecture

### CausalEmbedder

```
Input: positions (batch, seq, 2), times (batch, seq, 1)
├── Position encoder (2 → hidden)
├── Time encoder (1 → time_dim)
├── Fusion (hidden + time_dim → hidden)
├── Causal transformer (hidden dim, self-attention with mask)
└── Output projection (hidden → emb_size)

Output: embeddings (batch, seq, emb_size)
```

### Key Innovations

1. **Causal Attention**: `mask[i,j] = -inf if i < j` prevents future信息 leakage
2. **Time Encoding**: sin/cos time features with learnable scaling
3. **Trajectory Predictor**: Decodes smooth trajectories from embeddings

## Loss Function

```python
Loss = 
    time_weight * ||embedding_distance - elapsed_time||² +
    smoothness_weight * ||second_derivative(trajectory)||² +
    velocity_weight * ||velocity_variance||² +
    reverse_penalty * max(0, reverse_dist - forward_dist + margin)
```

## Expected Results

### Baseline (Symmetric)
- GD success: 0/5 (0%)
- CEM success: 0/5 (0%)
- Mean closest: ~150-200 cells

### Target (Causal)
- GD success: >50% on simple mazes
- CEM success: >70% on simple mazes  
- Mean closest: <50 cells on simple mazes

## Training Details

### Default Hyperparameters

- Learning rate: 1e-3
- Batch size: 64
- Embedding dim: 20
- Hidden dim: 128
- Transformer layers: 4
- Transformer heads: 4
- Epochs: 10000

### Key Loss Weights

- time_weight: 1.0
- smoothness_weight: 0.1
- velocity_weight: 0.01
- reverse_penalty_weight: 10.0

## Verification

### Check Training Progress

```bash
# Monitor with TensorBoard
tensorboard --logdir runs

# Watch for:
# - Decreasing time_loss
# - Stable smoothness_loss (< 0.1)
# - Stable velocity_loss (< 0.01)
```

### Visual Inspection

```bash
python main_causal.py --vis 30sec
# Shows embedding distance field to goal
```

## Debugging

### NaN Loss
```bash
# Reduce learning rate
python train_causal.py --lr 1e-4

# Increase weight decay
python train_causal.py --weight_decay 1e-3
```

### No Improvement
```bash
# Increase model capacity
python train_causal.py --hidden_dim 256 --num_layers 6

# Adjust loss weights
python train_causal.py --time_weight 2.0 --reverse_penalty_weight 20.0
```

## Next Steps

1. Train on your benchmark maps
2. Compare success rates to baseline
3. Tune loss weights for your use case
4. Deploy to real system if successful

## References

- `PROPOSAL.md` - Original design proposal
- `baseline_verification_results.txt` - Baseline performance
- `DOCUMENTATION.md` - Original symmetric embedding docs
- `EVALUATION.md` - Detailed evaluation guide

## License

Same as original project LICENSE (if any)
