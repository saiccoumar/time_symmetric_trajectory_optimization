# Implementation Summary: Causal Embedding for Trajectory Planning

## Overview

This document summarizes the implementation of the causal embedding approach from PROPOSAL.md to address the limitations of the symmetric embedding baseline (0% success rate on both GD and CEM planning).

## Baseline Failure Analysis

From `baseline_verification_results.txt`:
- **Gradient descent**: 0/5 success (0%)
- **CEM**: 0/5 success (0%)
- **Mean closest distance (GD)**: 195.01 cells
- **Mean closest distance (CEM)**: 153.69 cells

**Root Causes**:
1. Symmetric embedding: ||f(A) - f(B)|| = ||f(B) - f(A)||
2. No temporal ordering: embeddings don't encode time
3. Linear interpolation in embedding space doesn't correspond to valid trajectories
4. Metric field not usable for gradient-based planning

## Solution: Causal Embedding Architecture

### 1. CausalEmbedder (`causal_models.py`)

Key components:
- **Position encoder**: 2D coordinates → hidden representation
- **Time encoder**: Scalar time values → time features
- **Fusion layer**: Combine position + time features
- **Causal transformer**: Processes sequences with causal masking
- **Output projection**: Embedding space

**Key innovation**: Uses causal attention to ensure temporal order is preserved.

```python
class CausalEmbedder(nn.Module):
    def encode_start_goal(start_pos, start_time, goal_pos, goal_time):
        # Encode start and goal with their times
        # Process through causal transformer
        # Return embeddings with temporal ordering
        pass
```

### 2. CausalTrajectoryPredictor (`causal_models.py`)

Predicts trajectories given start/goal embeddings:
- Takes start_emb, goal_emb, and time values
- Outputs interpolated positions
- Encourages smooth, constant-velocity trajectories

### 3. CausalMetricLoss (`causal_models.py`)

Loss function with multiple components:
- **Time loss**: Embedding distance ≈ elapsed time
- **Smoothness loss**: Penalize jagged trajectories
- **Velocity loss**: Encourage constant velocity
- **Reverse penalty**: Enforce directionality (forward < reverse)

### 4. New Training Scripts

#### `train_causal.py`
- Trains causal embedding model
- Uses supervised trajectory data (linear interpolation作为GT)
- Logs to TensorBoard
- Periodic checkpointing

#### `main_causal.py`
- Full-featured training with visualization
- Supports loading checkpoints
- Can run inference mode

### 5. New Data Pipeline (`causal_datasets.py`)

#### CausalPathsDataset
- Generates (start, goal, time, trajectory) samples
- Includes ground truth trajectories for supervision
- Uses speed field for travel time estimation

## Expected Improvements

### Theoretical Improvements

1. **Directionality**: Forward travel time ≠ reverse travel time encoded
2. **Temporal structure**: Time is explicit dimension in embedding
3. **Monotonic evolution**: Timestamps ensure causal ordering
4. **Smarter interpolation**: Trajectory predictor uses learned dynamics

### Implementation Improvements

1. **Trajectory supervision**: Direct supervision on path interpolation
2. **Smoothness constraints**: Prevent jagged, invalid trajectories
3. **Velocity control**: Encourages constant-speed parameterization

## Command Reference

### Train

```bash
python train_causal.py \
  --map maps/u.png \
  --epochs 10000 \
  --emb_size 20 \
  --hidden_dim 128 \
  --num_layers 4 \
  --num_heads 4 \
  --time_weight 1.0 \
  --smoothness_weight 0.1 \
  --velocity_weight 0.01 \
  --reverse_penalty_weight 10.0
```

### Evaluate

```bash
python test_causal.py \
  --load checkpoints/causal_final.pth \
  --num_goals 40 \
  --map maps/big_maze.png
```

### Compare to Baseline

```bash
# Baseline (symmetric)
python test.py --load good_runs/large_maze_800_steps_good.pth

# Causal embedding
python test_causal.py --load checkpoints/causal_final.pth
```

## Monitoring Training

### Key Metrics to Watch

```
Step 1000: Total=0.4532, Time=0.2104, Smooth=0.0123, Vel=0.0018, RevPen=0.1123
```

**Success criteria**:
- Time loss decreases and stabilizes
- Smoothness loss stays small (< 0.1)
- Velocity loss stays small (< 0.01)
- Reverse penalty stays small (< 0.5)

### Visualization

```bash
python main_causal.py --vis 30sec
```

## Validation Checklist

- [ ] Time loss decreases during training
- [ ] Trajectories are smooth (low second derivative)
- [ ] Forward embedding distance < reverse distance
- [ ] CEM success rate > baseline (target: >20% improvement)
- [ ] GD success rate > baseline (target: >20% improvement)
- [ ] Final distance to goal < baseline

## Comparison to PROPOSAL.md

### Implemented

- ✓ Causal transformer architecture
- ✓ Time as explicit geometric dimension
- ✓ Causal attention masking
- ✓ Sequential embedding updates
- ✓ Forward time loss (embedding distance ≈ elapsed time)
- ✓ Smoothness loss (prevent jagged trajectories)
- ✓ Velocity loss (constant speed)
- ✓ Reverse penalty (directionality)
- ✓ Trajectory predictor network

### Future Enhancements

- [ ] Recurrent encoder variant (LSTM)
- [ ] Path-conditioned decoder
- [ ] Speed field integration (dynamic obstacles)
- [ ] Real-time trajectory optimization
- [ ] End-to-end with collision avoidance loss
- [ ] Multi-agent trajectory prediction

## Files Created

1. `causal_models.py` - Core models (CausalEmbedder, CausalTrajectoryPredictor, loss)
2. `causal_datasets.py` - Data generation and batching
3. `train_causal.py` - Minimal training script
4. `main_causal.py` - Full-featured training with visualization
5. `test_causal.py` - Evaluation using GD/CEM
6. `EVALUATION.md` - Detailed evaluation guide
7. `environment.yml` - Conda environment definition
8. `IMPLEMENTATION_SUMMARY.md` - This file

## Next Steps

1. **Run baseline training** to compare
2. **Compare success rates** between symmetric and causal embeddings
3. **Tune loss weights** for your specific environment
4. **Analyze failure modes** and adjust architecture
5. **Deploy to real robot** if evaluation succeeds

## Troubleshooting

### Training Not Converging
```bash
# Reduce learning rate
python train_causal.py --lr 1e-4

# Increase model capacity
python train_causal.py --hidden_dim 256 --num_layers 6

# Adjust loss weights
python train_causal.py --time_weight 2.0
```

### High Success Rate
If causal embedding doesn't outperform baseline:
- Check if time encoding is being learned
- Increase reverse_penalty_weight
- Verify trajectory supervision is working
- Check embedding dimension is sufficient

## References

- PROPOSAL.md - Detailed architectural proposal
- baseline_verification_results.txt - Baseline performance metrics
- DOCUMENTATION.md - Original symmetric embedding documentation
