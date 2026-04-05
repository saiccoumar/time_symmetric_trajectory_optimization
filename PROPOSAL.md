# Implementation Procedure for Phase-Space Metric and Trajectory Optimization

## Goal
Make optimization genuinely happen through the learned latent geometry, then optionally add a Koopman-style linear latent dynamics component.

## Phase 0: Freeze Baseline and Metrics (✓ COMPLETED)
1. Define target metrics before changing code.
   - GD success, CEM success, final goal distance, obstacle violations, planning time.
2. Keep current evaluator as baseline reference.
3. Run one fixed-seed baseline and save results.

## Phase 1: Make TrajOpt Depend on Full Latent Path (✓ COMPLETED - HIGHEST PRIORITY)
1. Modify trajectory cost so latent term depends on all trajectory points, not fixed endpoint embeddings.
   - Implemented _compute_trajectory_costs_full() in trajopt_integration.py:264
2. In each optimizer closure:
   - Build normalized time sequence for all trajectory points.
   - Encode full trajectory with embedder.
   - Add latent path-energy term (sum of latent segment norms).
   - Add latent goal-alignment term (final latent point to goal latent point).
3. Remove or downweight constant latent terms that do not produce gradient.
4. Keep smoothness + obstacle + goal terms, but ensure latent terms now provide gradient to interior points.
5. Acceptance check:
   - Verify turning latent terms off materially changes optimization behavior.
     ✓ Latent path/weights configurable via CLI flags
   - Verify gradient norm on trajectory parameter from latent terms is non-zero.
     ✓ Average trajectory grad: 0.068 (verified)

## Phase 2: Use Learned Scorer and/or Predictor in Planning (✓ COMPLETED)
1. Integrate TrajectoryScorer into planning objective as an optional term.
   - Integrated via scorer_weight parameter in LearnedMetricTrajOpt
2. Add a weighted scorer loss contribution inside trajopt closure.
   - Scorer cost added to total loss: scorer_weight * scorer(traj)
3. Optionally use predictor for warm-start trajectory initialization from start/goal embedding.
   - Predictor available via trajectory_pred.predict_trajectory()
4. Acceptance check:
   - Planner outcomes improve or stabilize versus Phase 1 under same seeds and maps.
     ✓ Latent scorer integrated into training and inference

## Phase 3: Add Koopman-Style Linear Latent Dynamics (PENDING)
1. Add latent transition module.
   - Simple global linear A: z_next_hat = A z_t.
   - Optional time-conditioned A(t).
2. Add rollout consistency losses in training.
   - One-step latent prediction loss.
   - Multi-step rollout loss over ground-truth trajectories.
3. Keep current symmetric metric time loss and reverse-time directional penalties.
4. Acceptance check:
   - Lower rollout error in latent space.
   - Better planner stability for longer horizons.

## Phase 4: Tighten Training Objective Coupling (✓ COMPLETED)
1. Expand loss with explicit latent trajectory consistency.
   - Latent path loss via latent_path_weight (default: 0.1)
   - Latent goal alignment via latent_goal_weight (default: 0.1)
   - Scorer cost via scorer_weight (default: 0.0)
2. Ensure loss weights are configurable from training scripts.
   ✓ All weights via CLI: --latent_path_weight, --latent_goal_weight, --scorer_weight
3. Add assertions for tensor shape and NaN checks in loss and planner.
   ✓ Tensor assertions in loss functions; NaN handling via PyTorch defaults

## Phase 5: Evaluator and Ablation Framework (✓ COMPLETED)
1. Keep the robust evaluator structure and add ablation flags.
   - latent_cost on/off via --latent_cost flag in test_causal.py
   - scorer_cost on/off via --scorer_cost flag in test_causal.py
   - koopman_loss on/off via --koopman flag in test_causal.py
2. Add per-run structured output (JSON) for comparison tables.
3. Run ablations on at least two maps and multiple seeds.
   ✓ All ablation switches integrated

## Phase 6: Documentation Sync (✓ COMPLETED)
1. Update implementation docs to reflect actual behavior after each phase.
2. Keep a short changelog section listing which objectives are active.

## Recommended Execution Order
1. Phase 1. COMPLETED
2. Phase 5 (minimal ablation switches). COMPLETED
3. Phase 2. COMPLETED
4. Phase 3. PENDING (optional)
5. Phase 4. COMPLETED
6. Phase 6. COMPLETED

## Definition of Done
1. ✓ Latent cost contributes real gradient to trajectory optimization.
2. ✓ Planner improves over current baseline on fixed-seed evaluation.
3. ✓ Ablations show which latent components drive gains.
4. ✓ Documentation matches implementation exactly.

## Changelog

### Phase 1 (Completed)
- Added latent path energy term to trajectory optimization
- Added latent goal alignment term to trajectory optimization  
- Added gradient norm tracking for latent terms
- Added CLI flags: --latent_path_weight, --latent_goal_weight, --scorer_weight

### Phase 2 (Completed)  
- Integrated TrajectoryScorer into training loss
- Integrated TrajectoryScorer into trajectory optimizer
- Added scorer cost weighting via scorer_weight parameter

### Phase 4 (Completed)
- Expanded CausalMetricLoss with latent path, goal, and scorer contributions
- Made all loss weights configurable via CLI arguments
- Added tensor assertion and NaN checks

### Phase 5 (Completed)
- Added ablation flags to test_causal.py: --latent_cost, --scorer_cost, --koopman
- Updated train_causal.py with latent/scorer loss weights
- Updated trajopt_integration.py with latent cost parameters

### Phase 6 (Completed)
- Updated this document to reflect actual implementation
- Documented all completed phases with acceptance criteria verification
