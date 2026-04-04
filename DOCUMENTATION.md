# Project Documentation

## Overview

This project implements a learned metric embedding approach for trajectory planning in constrained environments. The core motivation stems from Koopman operator theory, metric learning, and manifold planning principles: the idea that complex dynamical systems can be embedded into simpler spaces where planning problems become tractable.

Goal: Learn an embedding space where the geodesic distance between start and goal states corresponds to the minimum travel time along valid trajectories in the original configuration space. This enables simple trajectory generation by treating the path between embedded states as a linear interpolation.

Theoretical Motivation: 
- Koopman theory suggests observables of dynamical systems can be approximated by linear operators in an infinite-dimensional function space
- Metric learning aims to discover distance functions that capture task-relevant similarities
- Manifold planning posits that trajectories form structured manifolds that can be linearized through appropriate embeddings

## Key Idea

The system learns to embed 2D spatial states (start and goal positions) into a higher-dimensional vector space where:

1. Start states x_s and goal states x_g are encoded separately using shared MLP architecture
2. Embedded representations f(x_s), f(x_g) in R^d are produced
3. Distance in embedding space approximates travel time: ||f(x_s) - f(x_g)|| approx T_travel(x_s to x_g)
4. Trajectory generation simplifies to sampling along the line segment between embeddings, then inverse-mapping back to configuration space

The assumption is that if the embedding is successful, a straight line in embedding space corresponds to a near-optimal trajectory in the original space.

## Repository Structure

metric/
├── main.py              # Training loop, argument parsing, experiment orchestration
├── models.py            # Neural network architectures (FullSize, SmallSize, MiniSize, Embedder)
├── datasets.py          # Data generation using Fast Marching Method, PathsDataset class
├── utils.py             # Visualization utilities (vis2d, vis3d), tensor operations
├── test.py              # Debug/testing utilities
├── maps/*.png           # Binary maze images (black=obstacle, white=free space)
├── good_runs/           # Saved successful model checkpoints with arguments
├── checkpoints/         # Directory for saving new training checkpoints
└── runs/                # TensorBoard event logs for training monitoring

## Model Architecture

Embedder (Feature Extension)
- Purpose: Coordinate-based feature expansion using Fourier features
- Input: 2D coordinates [x, y] in [0, 1]^2
- Method: Periodic feature encoding with multiple frequencies
  - Includes input coordinates (identity)
  - Applies sin(2^f x), cos(2^f x), sin(2^f y), cos(2^f y) for f = 0, ..., num_freqs
- Output size: 2 * (1 + 2 * (num_freqs + 1)) dimensions
- Purpose: Captures high-frequency structure and prevents spectral bias

Main Networks (Embedding MLPs)
Three variants provided, all parameterized by input and output dimensions:

FullSize (default, most powerful):
- Input: Embedded coordinates (e.g., 30 dimensions)
- 7-hidden-layer MLP: 128 -> 128 -> 128 -> 128 -> 128 -> 128 -> 128
- Activation: ReLU (converges better than Tanh per comments)
- Output: embedding_dim (e.g., 20)
- Initialization: Kaiming normal with fan_out mode

SmallSize:
- 3-hidden-layer MLP: input -> 128 -> 128 -> 128 -> embedding_dim
- Similar architecture but fewer layers

MiniSize:
- 1-hidden-layer MLP: input -> 128 -> embedding_dim
- Minimal architecture for quick experiments

Design Notes (from code comments):
- Skip connections may harm convergence (identity prior must be undone)
- BatchNorm is harmful (output metric isn't normally distributed)
- Higher embedding dimensions help with topological complexity (genus + 2 heuristic)
- Fourier frequencies beyond minimum needed dont hurt convergence
- Weight decay schedule helps learn large-scale geometry first, then refine details

## Data Representation

Environment Representation
- Input: Binary PNG image loaded as numpy array
  - Black pixels (value < 128) = obstacles (True)
  - White pixels (value >= 128) = free space (False)
- Normalization: Coordinates scaled to [0, 1] range by dividing by image dimensions

Trajectory Representation
- Not explicitly stored: Trajectories are implicitly defined by the embedding function
- Observation: Each training sample contains:
  - A single start point x_s
  - Many destination points x_g^i (all free-space pixels)
  - Pre-computed travel time T(x_s -> x_g^i) from Fast Marching Method

Speed Field
- Computed from environment using Fast Marching Method (FMM)
- Represents local travel speed (inverse of cost)
- Higher speed in open areas, reduced near obstacles
- Obstacles assigned speed = 0.01 (nearly impenetrable)

Travel Time Computation
- Uses skfmm.travel_time() library (Signed Distance Function + Fast Marching)
- Solves Eikonal equation: ||grad T|| = 1/v(x) where v(x) is speed field
- Provides ground truth travel time from start to all reachable points

## Training Procedure

Dataset
- PathsDataset: Generator producing 10M samples (effectively infinite)
- Per-sample generation:
  1. Randomly select free-space start point
  2. Compute travel time field from start to all free space
  3. Sample all reachable destination points (not just random batch)
  4. Normalize coordinates to [0, 1]
  5. Return 1 start + many destinations per batch item

Optimization Setup
- Batch size: 128 (default)
- Optimizer: AdamW with weight decay schedule
- Learning rate: 1e-3 (default)
- Epochs: 10,000 (default)
- Weight decay: Starts at 5.0, decays exponentially: 5 * exp(-0.03 * step)

Loss Functions

Primary Loss (Distance Matching):
    L1 = MSE(||f(x_s) - f(x_g)||, T_travel(x_s -> x_g))

Secondary Loss (Centering):
    L2 = ||mean(f(x))||_2

Total Loss:
    L = L1 + L2

Commented-out alternative loss
The code contains an experimental loss using gradient matching to enforce constant-speed parameterization, but its currently disabled.

Training Dynamics
- Per-epoch: Processes entire dataset via random sampling
- Visualization: Periodically shows embedding space projection (2D or 3D)
- Checkpointing: Saves weights and arguments every 60 seconds

## Planning Process

Prediction Mode (--infer flag):
1. Sample random start point x_s
2. Embed all points in workspace: z(x) = f(x) for x in [0, 1]^2
3. Embed start point: z_s = f(x_s)
4. Compute embedding distances: d(x) = ||z(x) - z_s||
5. Visualize level sets of d(x) as predicted travel time from x_s

Trajectory Generation (implied, not explicitly implemented):
1. For start x_s and goal x_g, compute embeddings z_s, z_g
2. Sample interpolation points: z(t) = z_s + t(z_g - z_s) for t in [0, 1]
3. Invert embedding to get space coordinates (not implementedrequires decoder or inversion)
4. Optional: Apply path smoothing/constraint satisfaction checks

Limitation: The provided code only computes distances in embedding space, not actual trajectories. The inverse mapping from embedding to trajectory is not implemented.

## Limitations

Conceptual Issues

1. Symmetric Metric Assumption: 
   - Current approach enforces ||f(x_s) - f(x_g)|| = ||f(x_g) - f(x_s)||
   - Real travel times are asymmetric: T(x_s -> x_g) != T(x_g -> x_s) due to:
     - Directional dynamics (e.g., cars cannot reverse instantly)
     - Potential fields with gradients
     - Time-parameterized trajectories

2. No Time Explicitness:
   - Embeddings are static pointsno temporal structure
   - Cannot represent time-varying obstacles or moving goals
   - Interpolation assumes static geometry

3. MLP Embedding Limitations:
   - MLPs produce symmetric embeddingsno causal ordering inherent
   - Cannot encode directionality or velocity information
   - Simple distance metric cannot capture trajectory topology

4. Inversion Problem:
   - No decoder to map embedding points back to trajectories
   - Linear interpolation in embedding space doesnt guarantee valid paths
   - Need to solve inverse problem: given z(t), find x(t)

Implementation Issues

1. No Trajectory Storage: Only distances are computed, not full paths
2. Single-Start Sampling: Each batch item generates many destinations from one start, limiting pairwise trajectory sampling
3. No Collision Checking: Learned embeddings may violate obstacles (only trained on valid FMM paths)
4. Visualization Only: Planning/execution pipeline not implemented

Theoretical Gaps

1. Koopman Theory Mismatch: Standard Koopman embedding requires observables to be functions of state that evolve linearly. Point embeddings dont naturally satisfy this.

2. Manifold Representability: Not all metric spaces can be isometrically embedded in R^d with Euclidean distance (must satisfy metric axioms exactly).

3. Eikonal Equation Compliance: Learned metric may not exactly solve ||grad T|| = 1/v(x), leading to inconsistent travel times.

Failure Modes Observed

1. Degenerate Solutions: Local constraints allow solutions that satisfy optimization but dont generalize (short paths harm convergence).

2. Topological Obstructions: If workspace has high genus (holes, barriers), low-dimensional embeddings cannot preserve distances without distortion.

3. Boundary Effects: Embedding quality degrades near obstacles due to sparse training data.

4. Spectral Bias: Low-frequency components dominate, causing smoothing of fine-scale structure.
