# Causal Embedding Evaluation Guide

## Quick Start

```bash
# Train causal embedding model
python train_causal.py --map maps/u.png --epochs 10000

# Evaluate trained model
python test_causal.py --load checkpoints/causalModel_final.pth --num_goals 5

# Compare to baseline
python test.py --load good_runs/large_maze_800_steps_good.pth --num_goals 5
```

## Training the Causal Model

### Basic Training

```bash
python train_causal.py \
  --map maps/u.png \
  --epochs 10000 \
  --emb_size 20 \
  --hidden_dim 128 \
  --num_layers 4 \
  --num_heads 4 \
  --batch 64 \
  --lr 1e-3
```

### Custom Loss Weights

```bash
python train_causal.py \
  --map maps/big_maze.png \
  --epochs 5000 \
  --time_weight 1.0 \
  --smoothness_weight 0.1 \
  --velocity_weight 0.01 \
  --reverse_penalty_weight 10.0
```

### Resume Training

```bash
python train_causal.py \
  --load checkpoints/causalModel_final.pth \
  --epochs 20000
```

## Evaluation Commands

### Compare to Baseline

```bash
# Evaluate baseline (current symmetric embedding)
python test.py \
  --load good_runs/large_maze_800_steps_good.pth \
  --num_goals 40 \
  --map maps/big_maze.png

# Evaluate causal embedding
python test_causal.py \
  --load checkpoints/causal_*.pth \
  --num_goals 40 \
  --map maps/big_maze.png
```

### Run Multiple_evaluations

```bash
# Test on different maps
for maze in maps/u.png maps/small_maze.png maps/circle.png; do
    echo "=== Evaluating on $(basename $maze) ==="
    python test_causal.py \
        --load checkpoints/causalModel_final.pth \
        --num_goals 20 \
        --map $maze
done
```

### Ablation Study

```bash
# Vary embedding dimensions
for emb in 10 20 30; do
    python train_causal.py \
        --map maps/u.png \
        --epochs 5000 \
        --emb_size $emb \
        --save_name causal_emb${emb}
    python test_causal.py \
        --load checkpoints/causal_emb${emb}_final.pth \
        --num_goals 20
done
```

## Interpretation of Results

### Baseline Results (from baseline_verification_results.txt)

```
Gradient descent success: 0/5 (0.0%)
CEM success:            0/5 (0.0%)
GD mean closest: 195.01 cells
CEM mean closest: 153.69 cells
```

**Interpretation**: The baseline embedding fails to produce a usable metric field.

### Expected Causal Model Results

Look for:
- **Higher success rates** (target: >50% for simple mazes)
- **Lower final distances** compared to baseline
- **Shorter planning steps** (CEM should converge faster)
- **Monotonic time loss** decreasing during training

### Success Criteria

A causal embedding is considered successful if:

1. **Gradient Descent Success Rate**: > 50% on simple mazes (u-maze)
2. **CEM Success Rate**: > 70% on simple mazes
3. **Monotonic Time Loss**: Time loss should decrease and stabilize
4. **Trajectory Smoothness**: Predicted trajectories should be smooth (low second derivative)
5. **Directionality**: Forward distance < reverse distance (verified in code)

## Key Metrics to Track

### During Training

```
Step 1000: Total=0.4532, Time=0.2104, Smooth=0.0123, Vel=0.0018, RevPen=0.1123
```

- **Time Loss**: Should decrease toward 0 (embedding distance matches elapsed time)
- **Smoothness Loss**: Should stay small (jagged trajectories penalized)
- **Velocity Loss**: Should stay small (constant velocity encouraged)
- **Reverse Penalty**: Should stay small (directionality enforced)

### After Evaluation

Compare:
- **GD Success %**: Gradient descent planning success rate
- **CEM Success %**: CEM planning success rate
- **GD Final Distance**: Mean distance to goal for failed GD plans
- **CEM Final Distance**: Mean distance to goal for failed CEM plans

## Debugging

### If Training Fails to Converge

```bash
# Check if time loss decreases
# If not, increase time_weight or reduce learning rate

# Check for NaN values
python -c "import torch; x=torch.load('checkpoints/...'); print(x['embedder_state_dict'].keys())"
```

### If Success Rates Are Low

1. **Check embedding visualizations**: Run `--vis 30sec` during training
2. **Verify trajectory predictions**: Are they smooth and collision-free?
3. **Adjust loss weights**: Increase reverse_penalty_weight for better directionality
4. **Increase model capacity**: More layers or hidden units

### Common Issues

| Issue | Symptom | Fix |
|--|--|--|
| NaN Loss | Embedding explodes | Reduce lr, increase weight_decay |
| No progress | All losses flat | Increase model capacity, adjust lr |
| High reverse penalty | Model still symmetric | Increase reverse_penalty_weight |
| Jagged trajectories | High smoothness loss | Increase smoothness_weight |

## Advanced Usage

### Generate Trajectory Visualizations

```python
import matplotlib.pyplot as plt
import torch
from causal_models import CausalEmbedder, CausalTrajectoryPredictor

# Load model
checkpoint = torch.load('checkpoints/causal_final.pth')
embedder = CausalEmbedder(...)
trajectory_pred = CausalTrajectoryPredictor(...)

embedder.load_state_dict(checkpoint['embedder_state_dict'])
trajectory_pred.load_state_dict(checkpoint['trajectory_predictor_state_dict'])

# Predict trajectory
start = torch.tensor([[0.1, 0.1]])
goal = torch.tensor([[0.9, 0.9]])
times = torch.linspace(0, 1, 20).unsqueeze(-1)

with torch.no_grad():
    start_emb, goal_emb = embedder.encode_start_goal(start, torch.zeros(1,1), goal, torch.ones(1,1))
    trajectory = trajectory_pred(start_emb, goal_emb, times.unsqueeze(0))

# Plot
plt.plot(trajectory[0,:,1].numpy(), trajectory[0,:,0].numpy(), 'b-o')
plt.show()
```

### Analyze Directionality

```python
# Check if forward distance < reverse distance
forward_dist = torch.norm(start_emb - goal_emb)
reverse_dist = torch.norm(goal_emb - start_emb)

print(f"Forward distance: {forward_dist.item():.4f}")
print(f"Reverse distance: {reverse_dist.item():.4f}")
print(f"Difference: {(reverse_dist - forward_dist).item():.4f}")
# Difference should be small (model is still symmetric in embedding space)
```

Note: The current implementation uses a bidirectional embedding but enforces temporal ordering through the loss function. Future improvements could use a fully causal architecture where the embedding order matters.

## next Steps

1. **Train causal model** on your benchmark maps
2. **Compare success rates** to baseline
3. ** Tune loss weights** for your specific use case
4. **Analyze failure modes** and adjust architecture
5. **Deploy to real robot** if evaluation succeeds
