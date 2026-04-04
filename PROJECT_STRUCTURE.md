# Project Structure and File Descriptions

## Original Files (Symmetric Embedding Baseline)

```
metric/
├── main.py              # Training script for symmetric embedding
├── models.py            # Embedder, FullSize, SmallSize, MiniSize
├── datasets.py          # PathsDataset (FMM-based data generation)
├── utils.py             # Visualization, metrics, utilities
├── test.py              # Evaluation with GD/CEM
├── maps/                # Maze images
│   ├── u.png
│   ├── big_maze.png
│   ├── circle.png
│   ├── curly.png
│   └── small_maze.png
├── checkpoints/         # Model checkpoints
├── runs/                # TensorBoard logs
├── good_runs/           # Pre-trained models
├── DOCUMENTATION.md     # Original documentation
├── PROPOSAL.md          # Design proposal for causal embedding
└── baseline_verification_results.txt  # Baseline performance
```

## New Files (Causal Embedding Implementation)

```
metric/
├── causal_models.py        # Core models
│   ├── CausalEmbedder      # Causal trajectory encoder
│   ├── CausalTrajectoryPredictor  # Trajectory decoder
│   ├── CausalMetricLoss    # Loss function with temporal constraints
│   └── CausalEmbedderWithDecoder  # Variant with reconstruction
│
├── causal_datasets.py      # Data pipeline
│   ├── CausalPathsDataset  # Dataset with time information
│   └── collate_causal_batch  # Batch collation
│
├── train_causal.py         # Minimal training script
├── main_causal.py          # Full-featured training + visualization
└── test_causal.py          # Evaluation (GD/CEM with causal model)
```

## Documentation Files

```
metric/
├── DOCUMENTATION.md        # Original symmetric embedding docs
├── PROPOSAL.md            # Causal embedding design proposal
├── README_CAUSAL.md       # Quick start for causal model
├── EVALUATION.md          # Detailed evaluation guide
├── IMPLEMENTATION_SUMMARY.md  # Technical details
├── WORKFLOW.md            # Step-by-step workflow
└── PROJECT_STRUCTURE.md   # This file
```

## Configuration Files

```
metric/
├── environment.yml        # Conda environment (Python 3.11)
├── requirements.txt       # pip dependencies (optional)
├── environment.yml        # CUDA-enabled environment
└── .gitignore
```

## Model Architecture Files

```
causal_models.py - Key Components:

CausalEmbedder:
├── pos_encoder: 2D coordinates → hidden
├── time_encoder: scalar time → features
├── fusion: concat position + time → hidden
├── transformer: causal self-attention
└── proj: hidden → embedding_dim

CausalTrajectoryPredictor:
├── decoder: embedding + time → position
└── velocity_pred: constant velocity constraint

CausalMetricLoss:
├── time_loss: embedding dist ≈ elapsed time
├── smoothness_loss: penalize jagged paths
├── velocity_loss: constant speed
└── reverse_penalty: directionality constraint
```

## Data Flow

### Original (Symmetric)
```
Map (PNG)
    ↓
Load binary image
    ↓
FMM: compute travel time field
    ↓
Sample (start, goal, travel_time)
    ↓
Embedder: [start; goal] → embeddings
    ↓
Distance: ||emb_start - emb_goal||
    ↓
Loss: MSE(distance, travel_time)
    ↓
Backprop
```

### New (Causal)
```
Map (PNG)
    ↓
Load binary image + speed field
    ↓
Sample (start, goal, travel_time, trajectory)
    ↓
Encode: (start_pos, start_time) → start_emb
       (goal_pos, goal_time) → goal_emb
    ↓
Predict: start_emb, goal_emb, times → trajectory
    ↓
Loss: time + smoothness + velocity + reverse_penalty
    ↓
Backprop (with gradient clipping)
```

## Key Differences

| Aspect | Original (Symmetric) | New (Causal) |
|--|--|--|
| Embedding | Static points | Time-parameterized |
| Architecture | MLP | Causal transformer |
| Loss | Distance matching only | Multi-component (time/smooth/vel/reverse) |
| Trajectories | Not predicted | Explicitly predicted |
| Temporal Info | Discarded | Explicitly encoded |
| Directionality | Symmetric | Constrained (forward < reverse) |
| Supervision | Weak (distance only) | Strong (full trajectories) |

## Training Scripts

### `train_causal.py` (Minimal)
- Essential training loop
- No visualization
- Fast iteration

### `main_causal.py` (Full)
- Includes visualization
- TensorBoard logging
- Resumable training
- Checkpointing

## Evaluation Scripts

### `test.py` (Original)
- Evaluates symmetric embedding
- GD and CEM planning

### `test_causal.py` (New)
- Evaluates causal embedding
- Same GD/CEM planning
- Compatible metrics

## Output Files

### During Training
```
checkpoints/
├── causal_<timestamp>_steps1000.pth
├── causal_<timestamp>_steps2000.pth
└── causal_<timestamp>_final.pth

runs/
├── <timestamp>/
│   ├── events.out.tfevents.*
│   └── scalars.json
```

### Generated During Evaluation
```
stdout: Success rates, distance stats
```

## Command Reference

### Train
```bash
python train_causal.py --map maps/u.png --epochs 10000
python main_causal.py --map maps/big_maze.png --epochs 5000 --vis 30sec
```

### Evaluate
```bash
python test.py --load good_runs/large_maze_800_steps_good.pth
python test_causal.py --load checkpoints/causal_final.pth
```

### Compare
```bash
# Run both and compare success rates
python test.py --load <baseline> --num_goals 40 > baseline.txt
python test_causal.py --load <causal> --num_goals 40 > causal.txt
diff baseline.txt causal.txt
```

## File Sizes

| File | Lines | Description |
|--|--|--|
| causal_models.py | ~250 | Core architecture |
| causal_datasets.py | ~100 | Data pipeline |
| train_causal.py | ~180 | Minimal training |
| main_causal.py | ~200 | Full training |
| test_causal.py | ~300 | Evaluation |

## Dependency Graph

```
causal_models.py
├── torch.nn
└── torch.nn.functional

causal_datasets.py
├── causal_models
└── datasets (load_binary_image, speed_field)

train_causal.py
├── causal_models
├── causal_datasets
└── utils

main_causal.py
├── train_causal components
├── matplotlib (visualization)

test_causal.py
├── causal_models
├── causal_datasets
└── sklearn (optional)
```

## Configuration Parameters

### Model Parameters (in checkpoint args)
- `emb_size`: Embedding dimension (default: 20)
- `hidden_dim`: Transformer hidden dim (default: 128)
- `num_layers`: Transformer layers (default: 4)
- `num_heads`: Transformer heads (default: 4)

### Training Parameters
- `lr`: Learning rate (default: 1e-3)
- `batch`: Batch size (default: 64)
- `epochs`: Training steps (default: 10000)

### Loss Weights
- `time_weight`: Time loss (default: 1.0)
- `smoothness_weight`: Smoothness (default: 0.1)
- `velocity_weight`: Velocity (default: 0.01)
- `reverse_penalty_weight`: Directionality (default: 10.0)
