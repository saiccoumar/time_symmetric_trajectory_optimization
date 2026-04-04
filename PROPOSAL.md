# Proposed Architecture

## Motivation

The current approach fails due to fundamental misalignment with physical trajectory dynamics:

Time Asymmetry
- Real-world systems exhibit temporal irreversibility: vehicles cannot instantly reverse, systems have momentum, environments may change over time
- Travel time from state A to B typically differs from B to A: T(A->B) != T(B->A)
- Current symmetric embedding ||f(A) - f(B)|| = ||f(B) - f(A)|| cannot represent this asymmetry

Irreversible Dynamics
- Physical dynamics are governed by non-reversible differential equations (e.g.,ẋ = v, v >= 0 with friction)
- Reverse-time trajectories are often physically invalid or energy-prohibitive
- The embedding approach discards temporal order information needed to enforce causality

Limitations of Symmetric Metrics
- Euclidean distance in embedding space is inherently symmetric
- Metric spaces cannot distinguish forward from backward evolution
- This constraints the representable geometry to symmetric distances, incompatible with time-parameterized trajectories

Failure Modes of MLP Embeddings
- MLPs produce fixed-dimensional vectors without inherent temporal structure
- No mechanism to enforce monotonic time progression
- Interpolation creates straight lines with no regard for dynamical feasibility
- The embedding cannot encode velocity, acceleration, or directionality

Problems with Treating Trajectories as Reversible
- FMM travel time assumes isotropic speed field, but many systems have directional constraints
- Bidirectional path planning loses information about how trajectories actually evolve
- The learned metric may satisfy triangle inequality but fail to respect physical dynamics

## Key Idea

Introduce time as an explicit geometric dimension that forms the backbone of the embedding manifold:

Represent a trajectory as a sequence of时空 tuples:
    (x_0, t_0), (x_1, t_1), ..., (x_n, t_n)

Learn a representation where:
- Time is monotonically increasing: t_0 < t_1 < ... < t_n
- Embeddings depend causally on previous states: z(t) = f(z(t-1), x(t))
- Dynamics are encoded explicitly through time-parameterized evolution

This creates a directed manifold rather than a symmetric metric space, where distance depends on temporal ordering.

## Model Architecture

Suggested Network Design: Causal Transformer with Time Embedding

1. Temporal Encoding
   - Input: Sequence of (position, time) pairs
   - Positional encoding: sin/cos embeddings of position scaled to [0,1]
   - Time encoding: learnable embeddings or Fourier features of t
   - Concatenate position + time features per timestep

2. Causal Attention
   - Multi-head self-attention with causal mask (only attend to t' <= t)
   - Ensures embedding at time t depends only on past states
   - Prevents future information leakage during training

3. Sequential Update
   - Option A: Recurrent encoder -> h_t = LSTM(h_{t-1}, [x_t, t])
   - Option B: Transformer decoder with causal masking
   - Option C: MLP with skip connections through time

4. Output Representation
   - Per-timestep embeddings: z(t) in R^d
   - Optional: Global trajectory embedding via attention pooling
   - For planning: compare z_start at t_start to z_goal at t_goal

5. Alternative: Path-Conditioned RNN
   - Encoder RNN processes start-to-goal path
   - Hidden state evolves along trajectory
   - Final state encodes entire path with temporal order preserved

## Representation

Trajectory and State Encoding

1. Point Encoding
   - Each point x in configuration space encoded with its time coordinate
   - z(x, t) encodes both spatial location and temporal phase
   - Same spatial location at different times gets different embeddings

2. Path Encoding
   - Sequence: [(x_0, t_0), (x_1, t_1), ..., (x_n, t_n)]
   - Each element embedded independently then processed causally
   - Path representation captures temporal evolution of state

3. Start-Goal with Time
   - Encode as: [(x_start, t_start), (x_goal, t_goal)]
   - Trajectory is the causal path in embedding space from start to goal
   - Reverse ordering (goal -> start) produces different embedding

4. Invariant Properties
   - Time-translation equivariance: shifting all t by constant shifts embeddings
   - Time scaling: learned representations adapt to temporal resolution
   - Directional sensitivity: forward vs reverse sequences produce distinct embeddings

## Training Objective

Loss Functions and Constraints

1. Forward Travel Time Loss
   - L_time = MSE(||z(x_g, t_g) - z(x_s, t_s)||, t_g - t_s)
   - Embedding distance should approximate elapsed time
   - Enforces monotonic evolution along trajectory

2. Causal Consistency Loss
   - For intermediate points: ||z(x_t, t) - z(x_s, t_s)|| approx t - t_s
   - Ensures intermediate states align with temporal ordering
   - Can use sampled points along FMM-optimal path

3. Reverse Inconsistency Penalty
   - L_reverse = max(0, ||z(x_s, t_s) - z(x_g, t_g)|| - ||z(x_g, t_g) - z(x_s, t_s)||)
   - Encourages ||z_start -> z_goal|| < ||z_goal -> z_start|| when t_goal > t_start
   - Explicitly breaks symmetry

4. Dynamic Feasibility Loss
   - L_dyn = MSE(||z(t+dt) - z(t)|| / dt, v_max)
   - Encourages constant velocity in embedding space
   - Can model physical velocity constraints from speed field

5. Path Regularization
   - L_smooth = ||ddot(z(t))||^2 (second derivative penalizes jagged paths)
   - L_collision = penalty for embedding points violating constraints
   - Ensures embeddings correspond to physically valid trajectories

Total Loss:
    L = L_time + alpha * L_causal + beta * L_reverse + gamma * L_dyn + delta * L_smooth

## Inference

Trajectory Generation with Temporal Embeddings

1. ForwardPass
   - Given start (x_s, t_s) and goal (x_g, t_g)
   - Embed both: z_s = z(x_s, t_s), z_g = z(x_g, t_g)
   - Compute desired embedding trajectory: z(t) interpolating z_s to z_g
   - Time coordinate increases monotonically

2. Inverse Mapping (Decoder or Search)
   - Option A: Train additional decoder network: x(t) = decode(z(t), t)
   - Option B: Search for x(t) that minimizes ||z(x,t) - z_interp(t)||
   - Option C: Parametrize trajectory (e.g., Bezier curves) and optimize parameters

3. Constraint Satisfaction
   - Check each interpolated point x(t) satisfies workspace constraints
   - Apply optimization refinement to avoid obstacles
   - Post-process with collision-free sampling if needed

4. Velocity Control
   - Time parametrization controls speed along trajectory
   - Can adapt to dynamic obstacles by resampling in embedding space
   - Natural time evolution encoded in model

## Theoretical Implications

Relation to Koopman Theory and Manifold Learning

1. Koopman Operator Theory
   - Standard Koopman: observables g(x) evolve linearly: g(x(t)) = sum_i alpha_i(t) * phi_i(x)
   - Our approach: state-dependent temporal observables that evolve causally
   - Embedding z(x,t) acts as time-dependent observables
   - Linear evolution in embedding space approximates nonlinear dynamics

2. Manifold Learning with Directionality
   - Traditional manifold learning: symmetric geodesic distances
   - Our proposal: directed manifold with asymmetric distance d(z_s, z_g) != d(z_g, z_s)
   - Time provides orientation on the manifold
   - Geometry becomes a Finsler manifold (direction-dependent metric)

3. Causal Representations
   - Information flows from past to future in embedding space
   - Temporal ordering constrains representational capacity
   - May improve generalization by respecting causality

4. Dimensionality Tradeoffs
   - Higher dimensions may needed to separate temporal states
   - Embedding must encode both spatial and temporal information
   - D + 1 dimensions where D is spatial + time coordinate

## Potential Issues

Failure Modes and Theoretical Risks

1. Temporal Ambiguity
   - Same spatial state at different times may need distinguishable embeddings
   - If time encoding weak, model may collapse to spatial-only embedding
   - Solution: strong time feature conditioning, temporal contrastive loss

2. Training Instability
   - Causal models can suffer from vanishing gradients through long sequences
   - Attention mechanisms may become unstable with time features
   - Solution: gradient clipping, LayerNorm, residual connections

3. Inverted Index Problem
   - For planning, need to query: given z_interp(t), find x such that z(x,t) approx z_interp
   - No closed-form inverse: requires optimization or decoder
   - Solution: train explicit decoder network alongside encoder

4. Time Resolution Sensitivity
   - Model may be sensitive to temporal sampling density
   - Trajectories with different time resolutions produce different embeddings
   - Solution: normalize time coordinates, learn time-scale invariance

5. Overfitting to Training Time Scales
   - Model may memorize specific time ranges from training
   - Extrapolation beyond training time scales problematic
   - Solution: data augmentation with time warping, positional encoding

6. Computational Complexity
   - Transformers scale O(n^2) with trajectory length n
   - Recurrent models scale O(n) but parallelization harder
   - May limit practical trajectory length for real-time planning
   - Solution: sparse attention, hierarchical modeling

## Suggested Experiments

Validation Methodology

1. Baseline Comparison
   - Train current symmetric model on same data (Complete)
   - Compare embedding distance to actual travel time T(A->B) vs T(B->A)
   - Quantify symmetry breaking in our model

2. Directional Accuracy
   - Dataset: paired samples (A,B,T_AB) and (B,A,T_BA). Streamline dataset generation into npy files for cleaner processing. 
   - Evaluate how well model distinguishes forward vs reverse
   - Metrics: ranking accuracy, time prediction error by direction

3. Temporal Interpolation
   - Given start and goal, sample intermediate time points
   - Compare interpolated positions to ground truth FMM path
   - Metrics: path deviation, time-parameterization error

4. Dynamic Environment Extension
   - Generate datasets with moving obstacles or time-varying speed fields
   - Evaluate ability to plan in dynamic contexts
   - Compare to re-planning baseline

5. Ablation Studies
   - Remove time encoding: measure performance degradation
   - Remove causal masking: evaluate necessity of directionality
   - Vary embedding dimension: tradeoff between capacity and interpretability

6. Real-World Validation
   - Apply to robotic navigation with known dynamics
   - Collect trajectories with actual robot trajectories
   - Compare planning success, path optimality, collision rates

7. Manifold Visualization
   - Plot 2D/3D projections of embeddings
   - Show time evolution as colored trajectories
   - Demonstrate asymmetric distances (forward vs reverse paths)

8. Scaling Experiments
   - Vary trajectory length n
   - Evaluate computational cost vs accuracy
   - Determine practical limits for real-time planning

9. Comparison to Optimal Control
   - Compare learned embeddings to LQR, RRT*, MPC baselines
   - Evaluate suboptimality gap
   - Case studies where learned approach excels

10. Generalization Tests
   - Train on simple mazes, test on complex environments
   - Cross-map generalization: train on U-maze, test on maze.png
   - Measure embedding drift and accuracy degradation


Guiding principles:
1. Interpretability for trajectory generation in higher dimensional spaces
2. Reproducability, use the conda environment 'metric'
3. Address asymmetry in the learned space
4. Clean organization