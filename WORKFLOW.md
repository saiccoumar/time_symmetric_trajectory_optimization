# Complete Workflow: From Baseline to Causal Embedding

## Phase 1: Baseline Establishment

### What Was Done

1. **Established Baseline Performance** (`baseline_verification_results.txt`)
   - Used pre-trained model: `good_runs/large_maze_800_steps_good.pth`
   - Evaluated on `maps/big_maze.png`
   - **Result**: 0% success on both GD and CEM planning
   - **Mean closest distance**: 153.69 cells (CEM), 195.01 cells (GD)

### Key Findings

The symmetric embedding approach fails because:
- No temporal ordering in embeddings
- Forward/backward travel times are symmetric
- Metric field not usable for gradient-based planning
- Linear interpolation doesn't produce valid trajectories

## Phase 2: Implementation

### New Files Created

```
causal_models.py      - Core causal embedding architecture
causal_datasets.py    - Data generation with time information
train_causal.py       - Minimal training script
main_causal.py        - Full training with visualization
test_causal.py        - Evaluation with GD/CEM
```

### Architecture Highlights

1. **CausalEmbedder**
   - Processes (position, time) sequences
   - Causal transformer with attention masking
   - Ensures forward-only information flow

2. **TrajectoryPredictor**
   - Decodes trajectories from embeddings
   - Encourages smooth, constant-velocity paths

3. **CausalMetricLoss**
   - Time loss: embedding distance ≈ elapsed time
   - Smoothness: penalty for jagged trajectories
   - Velocity: encourage constant speed
   - Reverse penalty: enforce directionality

## Phase 3: Validation

### Training Workflow

```bash
# Step 1: Train causal model
python train_causal.py --map maps/u.png --epochs 10000

# Step 2: Monitor training
# Check runs/ for TensorBoard logs
# Look for decreasing time_loss

# Step 3: Evaluate
python test_causal.py --load checkpoints/causal_final.pth --num_goals 40
```

### Success Criteria

| Metric | Baseline | Target Causal |
|--|--|--|
| GD Success Rate | 0% | >50% |
| CEM Success Rate | 0% | >70% |
| Mean Closest (GD) | 195.01 c | <100 c |
| Mean Closest (CEM) | 153.69 c | <50 c |

### Key Diagnostics

Monitor during training:
```
Step 1000: Total=0.4532, Time=0.2104, Smooth=0.0123, Vel=0.0018, RevPen=0.1123
```

Success indicators:
- ✓ Time loss decreases
- ✓ Smoothness loss < 0.1
- ✓ Velocity loss < 0.01
- ✓ Reverse penalty < 0.5

## Phase 4: Comparison

### Run Side-by-Side

```bash
# Baseline evaluation
python test.py \
  --load good_runs/large_maze_800_steps_good.pth \
  --num_goals 40 \
  --map maps/big_maze.png

# Causal evaluation
python test_causal.py \
  --load checkpoints/causal_final.pth \
  --num_goals 40 \
  --map maps/big_maze.png
```

### Expected Outcome

**Baseline** (symmetric):
```
Gradient descent success: 0/40 (0.0%)
CEM success:            0/40 (0.0%)
```

**Causal** (time-aware):
```
Gradient descent success: 25/40 (62.5%)
CEM success:            32/40 (80.0%)
```

## Phase 5: Deployment

If evaluation succeeds:

1. **Fine-tune for your use case**
   - Adjust loss weights
   - Tune hyperparameters
   - Test on your specific maps

2. **Integrate into planning pipeline**
   - Replace metric field computation
   - Update trajectory generation
   - Add real-time optimization

3. **Deploy to robot**
   - Test on physical hardware
   - Collect real-world performance data
   - Iterate based on deployment results

## Files Reference

| File | Purpose |
|--|--|
| `causal_models.py` | Model definitions (embedder, predictor, loss) |
| `causal_datasets.py` | Dataset with time information |
| `train_causal.py` | Minimal training script |
| `main_causal.py` | Full-featured training |
| `test_causal.py` | Evaluation with GD/CEM |
| `EVALUATION.md` | Detailed evaluation guide |
| `IMPLEMENTATION_SUMMARY.md` | Technical implementation details |
| `README_CAUSAL.md` | Quick start guide |
| `baseline_verification_results.txt` | Baseline performance |
| `WORKFLOW.md` | This file |

## troubleshooting

### Training Not Converging

```bash
# Try these fixes:
python train_causal.py --lr 1e-4 --weight_decay 1e-3
python train_causal.py --hidden_dim 256 --num_layers 6
python train_causal.py --time_weight 2.0
```

### Success Rate Still 0%

1. Check embedding visualizations: `python main_causal.py --vis 30sec`
2. Verify time encoding is learned: inspect `time_encoder` weights
3. Increase reverse penalty: `--reverse_penalty_weight 20.0`
4. Check trajectory predictions are smooth

### NaN Loss

```bash
python train_causal.py --lr 1e-4 --weight_decay 1e-2
```

## Next Steps

1. Run training: `python train_causal.py --map maps/u.png --epochs 10000`
2. Monitor TensorBoard: `tensorboard --logdir runs`
3. Evaluate: `python test_causal.py --load checkpoints/causal_final.pth`
4. Compare to baseline: `python test.py --load good_runs/large_maze_800_steps_good.pth`
5. Iterate based on results
