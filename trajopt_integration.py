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
        device: str = 'cpu',
    ):
        self.embedder = embedder
        self.trajectory_pred = trajectory_pred
        self.workspace = workspace
        self.device = device
        self.h, self.w = workspace.shape
        
        # Set models to eval mode
        self.embedder.eval()
        self.trajectory_pred.eval()
        
        # Disable gradient tracking for models
        for param in self.embedder.parameters():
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
        
        Returns:
            optimized_trajectory: [n_points, 2] optimized trajectory
            info: dict with optimization statistics
        """
        # Initialize trajectory
        if initial_trajectory is None:
            t = np.linspace(0, 1, n_points).reshape(-1, 1)
            initial_trajectory = start_position * (1 - t) + goal_position * t

        # Optimize an unconstrained leaf parameter, then map to normalized coordinates in closure.
        init_traj = torch.tensor(initial_trajectory, dtype=torch.float32, device=self.device)
        denom = torch.tensor([self.h, self.w], device=self.device)
        init_norm = torch.clamp(init_traj / denom, 1e-4, 1 - 1e-4)
        trajectory_param = torch.nn.Parameter(torch.logit(init_norm.clamp(1e-4, 1 - 1e-4)))

        # Optimizer
        optimizer = torch.optim.LBFGS([trajectory_param], lr=learning_rate, max_iter=max_steps)
        
        # Encode start and goal
        start_tensor = torch.tensor(start_position, device=self.device)
        goal_tensor = torch.tensor(goal_position, device=self.device)
        
        start_norm = start_tensor / torch.tensor([self.h, self.w], device=self.device)
        goal_norm = goal_tensor / torch.tensor([self.h, self.w], device=self.device)
        
        start_emb, goal_emb = self.embedder.encode_start_goal(
            start_norm.unsqueeze(0),
            torch.zeros(1, 1, device=self.device),
            goal_norm.unsqueeze(0),
            torch.ones(1, 1, device=self.device),
        )
        
        def closure():
            optimizer.zero_grad()
            trajectory_norm = torch.sigmoid(trajectory_param)
            trajectory_norm = torch.clamp(trajectory_norm, 1e-4, 1 - 1e-4)
            
            # Denormalize for workspace checking
            traj_denorm = trajectory_norm * torch.tensor([self.h, self.w], device=self.device)
            
            # Compute costs
            costs = self._compute_trajectory_costs(
                trajectory_norm, traj_denorm,
                start_emb, goal_emb, goal_norm,
                smoothness_weight, obstacle_weight, goal_weight,
                use_embedding_gradient,
            )
            
            loss = costs['total']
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
        optimized_denorm = optimized * torch.tensor([self.h, self.w], device=self.device)
        
        # Compute final stats
        final_costs = self._compute_trajectory_costs(
            optimized, optimized_denorm,
            start_emb, goal_emb, goal_norm,
            smoothness_weight, obstacle_weight, goal_weight,
            use_embedding_gradient,
        )
        
        info = {
            'initial_trajectory': initial_trajectory,
            'optimized_trajectory': optimized_denorm.cpu().numpy(),
            'start_position': start_position,
            'goal_position': goal_position,
            'n_steps': max_steps,
            'final_cost': final_costs['total'].item(),
            'final_smoothness': final_costs['smoothness'].item(),
            'final_obstacles': final_costs['obstacles'].item(),
            'final_goal_dist': final_costs['goal_dist'].item(),
            'final_embedding_dist': final_costs['embedding_dist'].item(),
        }
        
        return optimized_denorm.cpu().numpy(), info
    
    def _compute_trajectory_costs(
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
    ) -> dict:
        """Compute all trajectory costs."""
        device = trajectory_norm.device
        n_points = trajectory_norm.size(0)
        
        # Smoothness: penalize acceleration
        if n_points >= 3:
            acceleration = trajectory_norm[2:] - 2 * trajectory_norm[1:-1] + trajectory_norm[:-2]
            smoothness = torch.norm(acceleration, p=2, dim=-1).mean()
        else:
            smoothness = torch.tensor(0.0, device=device)
        
        # Obstacle collisions
        traj_int = trajectory_denorm.long()
        max_idx = torch.tensor([self.h - 1, self.w - 1], device=device)
        traj_int = torch.minimum(torch.maximum(traj_int, torch.zeros_like(traj_int)), max_idx)
        
        obstacle_violations = 0
        for i in range(n_points):
            y, x = traj_int[i, 0].item(), traj_int[i, 1].item()
            if self.workspace[y, x]:
                obstacle_violations += 1
        
        obstacle_cost = torch.tensor(obstacle_violations, dtype=torch.float32, device=device) * obstacle_weight
        
        # Goal attraction
        goal_dist = torch.norm(trajectory_norm[-1] - goal_norm)
        
        # Embedding distance ( learned metric)
        if use_embedding_gradient:
            embedding_dist = torch.norm(start_emb - goal_emb)
        else:
            embedding_dist = torch.tensor(0.0, device=device)
        
        # Total cost
        total = smoothness_weight * smoothness + obstacle_cost + goal_weight * goal_dist + embedding_dist
        
        return {
            'total': total,
            'smoothness': smoothness,
            'obstacles': obstacle_cost,
            'goal_dist': goal_dist,
            'embedding_dist': embedding_dist,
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
        metric_field = causal_models.DifferentiableMetricField(self.embedder, resolution)

        field = metric_field(start_norm, goal_norm)
        
        return field


def run_trajopt_on_map(
    checkpoint_path: str,
    map_path: str,
    start_position: np.ndarray,
    goal_position: np.ndarray,
    device: str = 'cpu',
):
    """
   Load model and run trajectory optimization on a map.
    """
    # Load workspace
    workspace = load_binary_image(map_path)
    h, w = workspace.shape
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Get args
    args = checkpoint.get('args', {})
    emb_size = args.get('emb_size', 20)
    hidden_dim = args.get('hidden_dim', 128)
    num_layers = args.get('num_layers', 4)
    num_heads = args.get('num_heads', 4)
    
    # Create models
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
    
    embedder.load_state_dict(checkpoint['embedder_state_dict'])
    trajectory_pred.load_state_dict(checkpoint['trajectory_predictor_state_dict'])
    
    # Create optimizer
    optimizer = LearnedMetricTrajOpt(
        embedder=embedder,
        trajectory_pred=trajectory_pred,
        workspace=workspace,
        device=device,
    )
    
    # Optimize
    optimized_traj, info = optimizer.optimize_trajectory(
        start_position=start_position,
        goal_position=goal_position,
        n_points=20,
        max_steps=100,
        learning_rate=0.1,
    )
    
    return optimized_traj, info


def evaluate_trajopt_performance(
    checkpoint_path: str,
    map_path: str,
    n_goals: int = 10,
    device: str = 'cpu',
):
    """
    Evaluate trajopt performance on multiple goals.
    """
    workspace = load_binary_image(map_path)
    h, w = workspace.shape
    
    # Load model
    checkpoint = torch.load(checkpoint_path, map_location=device)
    args = checkpoint.get('args', {})
    emb_size = args.get('emb_size', 20)
    hidden_dim = args.get('hidden_dim', 128)
    
    embedder = causal_models.CausalEmbedder(
        position_dim=2,
        hidden_dim=hidden_dim,
        embedding_dim=emb_size,
    ).to(device)
    
    trajectory_pred = causal_models.CausalTrajectoryPredictor(
        embedding_dim=emb_size,
    ).to(device)
    
    embedder.load_state_dict(checkpoint['embedder_state_dict'])
    trajectory_pred.load_state_dict(checkpoint['trajectory_predictor_state_dict'])
    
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
            tt = skfmm.travel_time(zero_set, np.ones_like(workspace, dtype=float), narrow=10, dx=1e-2)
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
    
    print(f"TrajOpt Success Rate: {success_count}/{n_goals} ({100*success_count/n_goals:.1f}%)")
    print(f"Mean Final Distance: {mean_final_dist/n_goals:.2f} pixels")


def main():
    parser = argparse.ArgumentParser(description='Trajectory optimization with learned embedding')
    
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--map', type=str, default='maps/u.png', help='Map image')
    parser.add_argument('--start', type=str, default=None, help='Start position as "y,x"')
    parser.add_argument('--goal', type=str, default=None, help='Goal position as "y,x"')
    parser.add_argument('--n_goals', type=int, default=5, help='Number of goals for evaluation')
    parser.add_argument('--device', type=str, default='cpu', help='Device')
    
    args = parser.parse_args()
    
    device = args.device if torch.cuda.is_available() and args.device != 'cpu' else 'cpu'
    
    if args.start is None or args.goal is None:
        # Evaluate on random goals
        evaluate_trajopt_performance(args.checkpoint, args.map, args.n_goals, device)
    else:
        # Optimize specific trajectory
        start_y, start_x = map(int, args.start.split(','))
        goal_y, goal_x = map(int, args.goal.split(','))
        
        start_pos = np.array([start_y, start_x])
        goal_pos = np.array([goal_y, goal_x])
        
        optimized_traj, info = run_trajopt_on_map(
            args.checkpoint,
            args.map,
            start_pos,
            goal_pos,
            device,
        )
        
        print(f"Optimization complete!")
        print(f"Initial trajectory length: ~{np.linalg.norm(start_pos - goal_pos):.2f} pixels")
        print(f"Final trajectory length: ~{np.sum(np.linalg.norm(np.diff(optimized_traj, axis=0), axis=1)):.2f} pixels")
        print(f"Final goal distance: {info['final_goal_dist']:.2f} pixels")
        print(f"Obstacle violations: {info['final_obstacles']}")


if __name__ == '__main__':
    main()
