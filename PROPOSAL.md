# Implementation Procedure for Phase-Space Metric and Trajectory Optimization

## Goal
Make optimization genuinely happen through the learned latent geometry, then optionally add a Koopman-style linear latent dynamics component.

## Phase 0: Freeze Baseline and Metrics
1. Define target metrics before changing code.
   - GD success, CEM success, final goal distance, obstacle violations, planning time.
2. Keep current evaluator as baseline reference.
3. Run one fixed-seed baseline and save results.

## Phase 1: Make TrajOpt Depend on Full Latent Path (Highest Priority)
1. Modify trajectory cost so latent term depends on all trajectory points, not fixed endpoint embeddings.
2. In each optimizer closure:
   - Build normalized time sequence for all trajectory points.
   - Encode full trajectory with embedder.
   - Add latent path-energy term (for example, sum of latent segment norms).
   - Add latent goal-alignment term (final latent point to goal latent point).
3. Remove or downweight constant latent terms that do not produce gradient.
4. Keep smoothness + obstacle + goal terms, but ensure latent terms now provide gradient to interior points.
5. Acceptance check:
   - Verify turning latent terms off materially changes optimization behavior.
   - Verify gradient norm on trajectory parameter from latent terms is non-zero.

## Phase 2: Use Learned Scorer and/or Predictor in Planning
1. Integrate TrajectoryScorer into planning objective as an optional term.
2. Add a weighted scorer loss contribution inside trajopt closure.
3. Optionally use predictor for warm-start trajectory initialization from start/goal embedding.
4. Acceptance check:
   - Planner outcomes improve or stabilize versus Phase 1 under same seeds and maps.

## Phase 3: Add Koopman-Style Linear Latent Dynamics (Optional but Strategy-Aligned)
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

## Phase 4: Tighten Training Objective Coupling
1. Expand loss with explicit latent trajectory consistency.
   - Match latent arc-length to elapsed time across intermediate samples.
   - Penalize latent curvature if quasi-linear latent flow is desired.
2. Ensure loss weights are configurable from training scripts.
3. Add assertions for tensor shape and NaN checks in loss and planner.

## Phase 5: Evaluator and Ablation Framework
1. Keep the robust evaluator structure and add ablation flags.
   - latent_cost on/off.
   - scorer_cost on/off.
   - koopman_loss on/off.
2. Add per-run structured output (JSON) for comparison tables.
3. Run ablations on at least two maps and multiple seeds.

## Phase 6: Documentation Sync
1. Update implementation docs to reflect actual behavior after each phase.
2. Keep a short changelog section listing which objectives are active.

## Recommended Execution Order
1. Phase 1.
2. Phase 5 (minimal ablation switches).
3. Phase 2.
4. Phase 3.
5. Phase 4.
6. Phase 6.

## Definition of Done
1. Latent cost contributes real gradient to trajectory optimization.
2. Planner improves over current baseline on fixed-seed evaluation.
3. Ablations show which latent components drive gains.
4. Documentation matches implementation exactly.
