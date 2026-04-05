#!/usr/bin/env python3
"""
Trajectory optimization integration using learned causal embedding.

This script provides:
1. Gradient-based trajectory optimization in embedding space
2. Differentiable metric field computation
3. Trajectory scoring and refinement
4. Integration with existing causal embedding models
"""

import argparse
import torch
import numpy as np
from typing import Optional, Tuple

import causal_models
from datasets import load_binary_image


class LearnedMetricTrajOpt:
    """
    Trajectory optimization using learned causal embedding.

    The embedding provides:
    - A differentiable metric: d(z(start), z(goal))
    - Gradient information for optimization
    - Low-dimensional latent space for fast optimization
    """

    def __init__(
        self,
        embedder: causal_models.CausalEmbedder,
        trajectory_pred: causal_models.CausalTrajectoryPredictor,
        workspace: np.ndarray,
        device: str = "cpu",
        trajectory_scorer: Optional[causal_models.TrajectoryScorer] = None,
    ):
        self.embedder = embedder
        self.trajectory_pred = trajectory_pred
        self.workspace = workspace
        self.device = device
        self.h, self.w = workspace.shape
        self.trajectory_scorer = trajectory_scorer

        self.embedder.eval()
        self.trajectory_pred.eval()
        if self.trajectory_scorer is not None:
            self.trajectory_scorer.eval()

        for param in self.embedder.parameters():
            param.requires_grad = False
        for param in self.trajectory_pred.parameters():
            param.requires_grad = False
        if self.trajectory_scorer is not None:
            for param in self.trajectory_scorer.parameters():
                param.requires_grad = False
        for param in self.trajectory_pred.parameters():
            param.requires_grad = False

    def optimize_trajectory(
        self,
        start_position: np.ndarray,
        goal_position: np.ndarray,
        initial_trajectory: Optional[np.ndarray] = None,
        n_points: int = 20,
        max_steps: int = 100,
        learning_rate: float = 0.1,
        smoothness_weight: float = 0.1,
        obstacle_weight: float = 10.0,
        goal_weight: float = 1.0,
        use_embedding_gradient: bool = True,
        latent_path_weight: float = 1.0,
        latent_goal_weight: float = 0.5,
        scorer_weight: float = 0.0,
        use_latent_scorer: bool = True,
    ) -> Tuple[np.ndarray, dict]:
        """
        Optimize trajectory using gradient descent in embedding space.

        Args:
            start_position: [2] array, start coordinates [y, x]
            goal_position: [2] array, goal coordinates [y, x]
            initial_trajectory: [n_points, 2] initial guess, None = linear interpolation
            n_points: number of trajectory points
            max_steps: max optimization iterations
            learning_rate: gradient descent step size
            smoothness_weight: smoothness regularization
            obstacle_weight: obstacle penalty
            goal_weight: goal attraction
            use_embedding_gradient: use learned metric gradients
            latent_path_weight: weight of latent path energy term
            latent_goal_weight: weight of latent goal alignment term
            scorer_weight: weight of learned scorer term
            use_latent_scorer: use trajectory scorer network

        Returns:
            optimized_trajectory: [n_points, 2] optimized trajectory
            info: dict with optimization statistics
        """
        # Initialize trajectory
        if initial_trajectory is None:
            t = np.linspace(0, 1, n_points).reshape(-1, 1)
            initial_trajectory = start_position * (1 - t) + goal_position * t

        # Optimize an unconstrained leaf parameter, then map to normalized coordinates in closure.
        init_traj = torch.tensor(
            initial_trajectory, dtype=torch.float32, device=self.device
        )
        denom = torch.tensor([self.h, self.w], device=self.device)
        init_norm = torch.clamp(init_traj / denom, 1e-4, 1 - 1e-4)
        trajectory_param = torch.nn.Parameter(
            torch.logit(init_norm.clamp(1e-4, 1 - 1e-4))
        )

        # Optimizer
        optimizer = torch.optim.LBFGS(
            [trajectory_param], lr=learning_rate, max_iter=max_steps
        )

        start_tensor = torch.tensor(start_position, device=self.device)
        goal_tensor = torch.tensor(goal_position, device=self.device)

        start_norm = start_tensor / torch.tensor([self.h, self.w], device=self.device)
        goal_norm = goal_tensor / torch.tensor([self.h, self.w], device=self.device)

        start_norm_enc = start_norm.unsqueeze(0)
        goal_norm_enc = goal_norm.unsqueeze(0)

        start_emb, goal_emb = self.embedder.encode_start_goal(
            start_norm_enc,
            torch.zeros(1, 1, device=self.device),
            goal_norm_enc,
            torch.ones(1, 1, device=self.device),
        )

        def closure():
            optimizer.zero_grad()
            trajectory_norm = torch.sigmoid(trajectory_param)
            trajectory_norm = torch.clamp(trajectory_norm, 1e-4, 1 - 1e-4)

            traj_denorm = trajectory_norm * torch.tensor(
                [self.h, self.w], device=self.device
            )

            costs = self._compute_trajectory_costs_full(
                trajectory_norm,
                traj_denorm,
                start_emb,
                goal_emb,
                goal_norm,
                smoothness_weight,
                obstacle_weight,
                goal_weight,
                use_embedding_gradient,
                latent_path_weight,
                latent_goal_weight,
                scorer_weight,
                use_latent_scorer,
            )

            loss = costs["total"]
            loss.backward()

            return loss

        # Run optimization
        try:
            optimizer.step(closure)
        except Exception as e:
            print(f"Optimization warning: {e}")

        # Get final trajectory
        with torch.no_grad():
            optimized = torch.sigmoid(trajectory_param).detach().clone()
            optimized = torch.clamp(optimized, 1e-4, 1 - 1e-4)

        # Denormalize
        optimized_denorm = optimized * torch.tensor(
            [self.h, self.w], device=self.device
        )

        # Compute final stats
        final_costs = self._compute_trajectory_costs_full(
            optimized,
            optimized_denorm,
            start_emb,
            goal_emb,
            goal_norm,
            smoothness_weight,
            obstacle_weight,
            goal_weight,
            use_embedding_gradient,
            latent_path_weight,
            latent_goal_weight,
            scorer_weight,
            use_latent_scorer,
        )

        info = {
            "initial_trajectory": initial_trajectory,
            "optimized_trajectory": optimized_denorm.cpu().numpy(),
            "start_position": start_position,
            "goal_position": goal_position,
            "n_steps": max_steps,
            "final_cost": final_costs["total"].item(),
            "final_smoothness": final_costs["smoothness"].item(),
            "final_obstacles": final_costs["obstacles"].item(),
            "final_goal_dist": final_costs["goal_dist"].item(),
            "final_embedding_dist": final_costs["embedding_dist"].item(),
            "final_latent_path": final_costs["latent_path"].item(),
            "final_latent_goal": final_costs["latent_goal"].item(),
            "final_scorer": final_costs["scorer"].item()
            if "scorer" in final_costs
            else 0.0,
            "gradients": self._compute_gradient_norms(
                optimized,
                optimized_denorm,
                start_emb,
                goal_emb,
                goal_norm,
                latent_path_weight,
                latent_goal_weight,
                scorer_weight,
                use_latent_scorer,
            )
            if latent_path_weight > 0 or scorer_weight > 0
            else None,
        }

        return optimized_denorm.cpu().numpy(), info

    def _compute_trajectory_costs_full(
        self,
        trajectory_norm: torch.Tensor,
        trajectory_denorm: torch.Tensor,
        start_emb: torch.Tensor,
        goal_emb: torch.Tensor,
        goal_norm: torch.Tensor,
        smoothness_weight: float,
        obstacle_weight: float,
        goal_weight: float,
        use_embedding_gradient: bool,
        latent_path_weight: float,
        latent_goal_weight: float,
        scorer_weight: float,
        use_latent_scorer: bool,
    ) -> dict:
        """Compute all trajectory costs including latent path terms."""
        device = trajectory_norm.device
        n_points = trajectory_norm.size(0)

        # Smoothness: penalize acceleration
        if n_points >= 3:
            acceleration = (
                trajectory_norm[2:] - 2 * trajectory_norm[1:-1] + trajectory_norm[:-2]
            )
            smoothness = torch.norm(acceleration, p=2, dim=-1).mean()
        else:
            smoothness = torch.tensor(0.0, device=device)

        # Obstacle collisions
        traj_int = trajectory_denorm.long()
        max_idx = torch.tensor([self.h - 1, self.w - 1], device=device)
        traj_int = torch.minimum(
            torch.maximum(traj_int, torch.zeros_like(traj_int)), max_idx
        )

        obstacle_violations = 0
        for i in range(n_points):
            y, x = traj_int[i, 0].item(), traj_int[i, 1].item()
            if self.workspace[y, x]:
                obstacle_violations += 1

        obstacle_cost = (
            torch.tensor(obstacle_violations, dtype=torch.float32, device=device)
            * obstacle_weight
        )

        # Goal attraction
        goal_dist = torch.norm(trajectory_norm[-1] - goal_norm)

        # Encode full trajectory for latent computations
        times = torch.linspace(0, 1, n_points, device=device).unsqueeze(1).expand(-1, 1)
        times = times.unsqueeze(0)  # [1, n_points, 1]

        with torch.enable_grad():
            all_embeddings = self.embedder(trajectory_norm.unsqueeze(0), times)

        # Latent path energy: sum of latent segment norms
        if n_points > 1 and latent_path_weight > 0:
            latent_segments = all_embeddings[0, 1:] - all_embeddings[0, :-1]
            latent_path = torch.norm(latent_segments, p=2, dim=-1).mean()
        else:
            latent_path = torch.tensor(0.0, device=device)

        # Latent goal alignment: final latent point to goal latent point
        if latent_goal_weight > 0:
            latent_goal_dist = torch.norm(all_embeddings[0, -1] - goal_emb[0])
        else:
            latent_goal_dist = torch.tensor(0.0, device=device)

        # Trajectory scorer
        if (
            scorer_weight > 0
            and use_latent_scorer
            and hasattr(self, "trajectory_scorer")
            and self.trajectory_scorer is not None
        ):
            scorer = self.trajectory_scorer(trajectory_norm.unsqueeze(0))
            scorer_cost = scorer.mean()
        else:
            scorer_cost = torch.tensor(0.0, device=device)

        # Total cost
        total = (
            smoothness_weight * smoothness
            + obstacle_cost
            + goal_weight * goal_dist
            + latent_path_weight * latent_path
            + latent_goal_weight * latent_goal_dist
            + scorer_weight * scorer_cost
        )

        result = {
            "total": total,
            "smoothness": smoothness,
            "obstacles": obstacle_cost,
            "goal_dist": goal_dist,
            "embedding_dist": torch.norm(start_emb - goal_emb),
            "latent_path": latent_path,
            "latent_goal": latent_goal_dist,
            "scorer": scorer_cost,
        }

        return result

    def _compute_gradient_norms(
        self,
        trajectory_norm: torch.Tensor,
        trajectory_denorm: torch.Tensor,
        start_emb: torch.Tensor,
        goal_emb: torch.Tensor,
        goal_norm: torch.Tensor,
        latent_path_weight: float,
        latent_goal_weight: float,
        scorer_weight: float,
        use_latent_scorer: bool,
    ) -> dict:
        """Compute gradient norms for latent terms to verify gradient flow."""
        device = trajectory_norm.device
        n_points = trajectory_norm.size(0)

        times = torch.linspace(0, 1, n_points, device=device).unsqueeze(1).expand(-1, 1)
        times = times.unsqueeze(0)

        with torch.enable_grad():
            trajectory_norm_copy = trajectory_norm.clone().detach().requires_grad_(True)
            all_embeddings = self.embedder(trajectory_norm_copy.unsqueeze(0), times)

            latent_path_term = torch.tensor(0.0, device=device)
            if n_points > 1 and latent_path_weight > 0:
                latent_segments = all_embeddings[0, 1:] - all_embeddings[0, :-1]
                latent_path_term = torch.norm(latent_segments, p=2, dim=-1).mean()

            latent_goal_term = torch.tensor(0.0, device=device)
            if latent_goal_weight > 0:
                latent_goal_term = torch.norm(all_embeddings[0, -1] - goal_emb[0])

            scorer_term = torch.tensor(0.0, device=device)
            if (
                scorer_weight > 0
                and use_latent_scorer
                and self.trajectory_scorer is not None
            ):
                scorer_term = self.trajectory_scorer(
                    trajectory_norm_copy.unsqueeze(0)
                ).mean()

            total = (
                latent_path_weight * latent_path_term
                + latent_goal_weight * latent_goal_term
                + scorer_weight * scorer_term
            )

            if total.item() > 0:
                total.backward()
                grad_norms = torch.norm(trajectory_norm_copy.grad, p=2, dim=-1)
                return {
                    "latent_path_grad_norm": (
                        latent_path_weight
                        * torch.norm(
                            all_embeddings.grad[0, 1:] - all_embeddings.grad[0, :-1],
                            p=2,
                        ).item()
                        if all_embeddings.grad is not None
                        else 0.0
                    ),
                    "latent_goal_grad_norm": (
                        latent_goal_weight
                        * torch.norm(all_embeddings.grad[0, -1], p=2).item()
                        if all_embeddings.grad is not None
                        else 0.0
                    ),
                    "scorer_grad_norm": (
                        scorer_weight
                        * torch.norm(trajectory_norm_copy.grad, p=2).item()
                        if trajectory_norm_copy.grad is not None
                        else 0.0
                    ),
                    "avg_trajectory_grad_norm": grad_norms.mean().item(),
                    "max_trajectory_grad_norm": grad_norms.max().item(),
                }

        return {
            "latent_path_grad_norm": 0.0,
            "latent_goal_grad_norm": 0.0,
            "scorer_grad_norm": 0.0,
            "avg_trajectory_grad_norm": 0.0,
            "max_trajectory_grad_norm": 0.0,
        }


    def compute_differentiable_metric(
        self,
        start_position: np.ndarray,
        goal_position: np.ndarray,
        resolution: int = 100,
    ) -> torch.Tensor:
        """
        Compute differentiable distance metric field.

        Returns:
            field: [resolution, resolution] differentiable distance to goal
        """
        start_tensor = torch.tensor(start_position, device=self.device)
        goal_tensor = torch.tensor(goal_position, device=self.device)

        start_norm = start_tensor / torch.tensor([self.h, self.w], device=self.device)
        goal_norm = goal_tensor / torch.tensor([self.h, self.w], device=self.device)
        assert start_norm.shape[-1] == 2 and goal_norm.shape[-1] == 2

        # Use differentiable metric field
        metric_field = causal_models.DifferentiableMetricField(
            self.embedder, resolution
        )

        field = metric_field(start_norm, goal_norm)

        return field


def run_trajopt_on_map(
    checkpoint_path: str,
    map_path: str,
    start_position: np.ndarray,
    goal_position: np.ndarray,
    device: str = "cpu",
    use_latent_scorer: bool = True,
):
    """
    Load model and run trajectory optimization on a map.
    """
    workspace = load_binary_image(map_path)
    h, w = workspace.shape

    checkpoint = torch.load(checkpoint_path, map_location=device)

    args = checkpoint.get("args", {})
    emb_size = args.get("emb_size", 20)
    hidden_dim = args.get("hidden_dim", 128)
    num_layers = args.get("num_layers", 4)
    num_heads = args.get("num_heads", 4)

    embedder = causal_models.CausalEmbedder(
        position_dim=2,
        hidden_dim=hidden_dim,
        embedding_dim=emb_size,
        num_layers=num_layers,
        num_heads=num_heads,
    ).to(device)

    trajectory_pred = causal_models.CausalTrajectoryPredictor(
        embedding_dim=emb_size,
        hidden_dim=hidden_dim,
    ).to(device)

    embedder.load_state_dict(checkpoint["embedder_state_dict"])
    trajectory_pred.load_state_dict(checkpoint["trajectory_predictor_state_dict"])

    trajectory_scorer = None
    if use_latent_scorer and "traj_scorer_state_dict" in checkpoint:
        trajectory_scorer = causal_models.TrajectoryScorer(
            embedder,
            embedding_dim=emb_size,
        ).to(device)
        trajectory_scorer.load_state_dict(checkpoint["traj_scorer_state_dict"])

    optimizer = LearnedMetricTrajOpt(
        embedder=embedder,
        trajectory_pred=trajectory_pred,
        workspace=workspace,
        device=device,
        trajectory_scorer=trajectory_scorer,
    )

    optimized_traj, info = optimizer.optimize_trajectory(
        start_position=start_position,
        goal_position=goal_position,
        n_points=20,
        max_steps=100,
        learning_rate=0.1,
        use_latent_scorer=use_latent_scorer,
    )

    return optimized_traj, info


def evaluate_trajopt_performance(
    checkpoint_path: str,
    map_path: str,
    n_goals: int = 10,
    device: str = "cpu",
    use_latent_scorer: bool = True,
):
    """
    Evaluate trajopt performance on multiple goals.
    """
    workspace = load_binary_image(map_path)
    h, w = workspace.shape

    # Load model
    checkpoint = torch.load(checkpoint_path, map_location=device)
    args = checkpoint.get("args", {})
    emb_size = args.get("emb_size", 20)
    hidden_dim = args.get("hidden_dim", 128)

    embedder = causal_models.CausalEmbedder(
        position_dim=2,
        hidden_dim=hidden_dim,
        embedding_dim=emb_size,
    ).to(device)

    trajectory_pred = causal_models.CausalTrajectoryPredictor(
        embedding_dim=emb_size,
    ).to(device)

    embedder.load_state_dict(checkpoint["embedder_state_dict"])
    trajectory_pred.load_state_dict(checkpoint["trajectory_predictor_state_dict"])

    optimizer = LearnedMetricTrajOpt(
        embedder=embedder,
        trajectory_pred=trajectory_pred,
        workspace=workspace,
        device=device,
    )

    # Sample start and goals
    free_y, free_x = np.where(workspace == False)
    start_idx = np.random.randint(0, len(free_y))
    start_pos = np.array([free_y[start_idx], free_x[start_idx]])

    success_count = 0
    mean_final_dist = 0

    for _ in range(n_goals):
        goal_idx = np.random.randint(0, len(free_y))
        goal_pos = np.array([free_y[goal_idx], free_x[goal_idx]])

        # Check if reachable (FMM distance < threshold)
        try:
            import skfmm

            zero_set = np.ones_like(workspace, dtype=int)
            zero_set[start_pos[0], start_pos[1]] = -1
            tt = skfmm.travel_time(
                zero_set, np.ones_like(workspace, dtype=float), narrow=10, dx=1e-2
            )
            if tt[goal_pos[0], goal_pos[1]] > np.sqrt(h**2 + w**2) * 2:
                continue  # Too far, probably unreachable
        except:
            pass

        # Optimize
        traj, info = optimizer.optimize_trajectory(
            start_pos,
            goal_pos,
            n_points=20,
            max_steps=50,
        )

        # Check success
        final_dist = np.linalg.norm(traj[-1] - goal_pos)
        mean_final_dist += final_dist

        if final_dist < 5:  # Within 5 pixels
            success_count += 1

    print(
        f"TrajOpt Success Rate: {success_count}/{n_goals} ({100 * success_count / n_goals:.1f}%)"
    )
    print(f"Mean Final Distance: {mean_final_dist / n_goals:.2f} pixels")


def main():
    parser = argparse.ArgumentParser(
        description="Trajectory optimization with learned embedding"
    )

    parser.add_argument(
        "--checkpoint", type=str, required=True, help="Path to model checkpoint"
    )
    parser.add_argument("--map", type=str, default="maps/u.png", help="Map image")
    parser.add_argument(
        "--start", type=str, default=None, help='Start position as "y,x"'
    )
    parser.add_argument("--goal", type=str, default=None, help='Goal position as "y,x"')
    parser.add_argument(
        "--n_goals", type=int, default=5, help="Number of goals for evaluation"
    )
    parser.add_argument("--device", type=str, default="cpu", help="Device")
    parser.add_argument(
        "--use_latent_scorer",
        action="store_true",
        default=False,
        help="Use trajectory scorer network",
    )

    args = parser.parse_args()

    device = (
        args.device if torch.cuda.is_available() and args.device != "cpu" else "cpu"
    )

    if args.start is None or args.goal is None:
        # Evaluate on random goals
        evaluate_trajopt_performance(
            args.checkpoint, args.map, args.n_goals, device, args.use_latent_scorer
        )
    else:
        # Optimize specific trajectory
        start_y, start_x = map(int, args.start.split(","))
        goal_y, goal_x = map(int, args.goal.split(","))

        start_pos = np.array([start_y, start_x])
        goal_pos = np.array([goal_y, goal_x])

        optimized_traj, info = run_trajopt_on_map(
            args.checkpoint,
            args.map,
            start_pos,
            goal_pos,
            device,
            args.use_latent_scorer,
        )

        print(f"Optimization complete!")
        print(
            f"Initial trajectory length: ~{np.linalg.norm(start_pos - goal_pos):.2f} pixels"
        )
        print(
            f"Final trajectory length: ~{np.sum(np.linalg.norm(np.diff(optimized_traj, axis=0), axis=1)):.2f} pixels"
        )
        print(f"Final goal distance: {info['final_goal_dist']:.2f} pixels")
        print(f"Obstacle violations: {info['final_obstacles']}")
        print(f"Final latent path: {info['final_latent_path']:.4f}")
        print(f"Final latent goal: {info['final_latent_goal']:.4f}")
        if info.get("final_scorer", 0) > 0:
            print(f"Final scorer: {info['final_scorer']:.4f}")
        if info.get("gradients") is not None:
            print("Gradient norms from latent terms:")
            grad = info["gradients"]
            print(f"  Latent path: {grad.get('latent_path_grad_norm', 0):.6f}")
            print(f"  Latent goal: {grad.get('latent_goal_grad_norm', 0):.6f}")
            print(
                f"  Average trajectory: {grad.get('avg_trajectory_grad_norm', 0):.6f}"
            )


if __name__ == "__main__":
    main()
