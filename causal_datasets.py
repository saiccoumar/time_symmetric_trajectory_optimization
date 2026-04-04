import numpy as np
import torch
from torch.utils.data import Dataset


def gradient_descent_trajopt(
    start_point,
    goal_point,
    workspace,
    speed_field,
    n_points=20,
    max_steps=200,
    learning_rate=0.1,
    smoothness_weight=0.1,
    obstacle_weight=100.0,
    return_info=False,
):
    """
    Basic gradient descent trajectory optimization for clean start/goal pairs.
    
    Args:
        start_point: (y, x) coordinates
        goal_point: (y, x) coordinates  
        workspace: binary occupancy map (True=obstacle)
        speed_field: scalar speed at each point
        n_points: number of trajectory points
        max_steps: max optimization iterations
        learning_rate: gradient descent step size
        smoothness_weight: weight of smoothness regularization
        obstacle_weight: penalty for obstacles
    
    Returns:
        trajectory: (n_points, 2) normalized trajectory
        info: dict with optimization stats (if return_info)
    """
    h, w = workspace.shape
    
    # Initialize: linear interpolation
    t = np.linspace(0, 1, n_points, dtype=np.float32).reshape(-1, 1)
    trajectory = start_point * (1 - t) + goal_point * t
    
    # Convert to normalized coordinates for optimization
    trajectory_norm = trajectory.astype(np.float32) / np.array([h, w], dtype=np.float32)
    trajectory_norm = np.clip(trajectory_norm, 1e-4, 1 - 1e-4)
    
    # Add small perturbation to start
    trajectory_norm[0] = np.array([start_point[0]/h, start_point[1]/w])
    trajectory_norm[-1] = np.array([goal_point[0]/h, goal_point[1]/w])
    
    # Optimization loop
    for step in range(max_steps):
        # Ensure endpoints stay fixed
        grad = np.zeros_like(trajectory_norm)
        
        # Compute gradient w.r.t. each intermediate point
        for i in range(1, n_points - 1):
            # Current point
            y, x = trajectory_norm[i]
            
            # Convert to integer coordinates for workspace lookup
            yi = int(np.clip(y * h, 0, h - 1))
            xi = int(np.clip(x * w, 0, w - 1))
            
            # Obstacle gradient: push away from obstacles
            if workspace[yi, xi]:
                # Compute repulsive force from nearest free space
                free_y, free_x = np.where(workspace == False)
                if len(free_y) > 0:
                    dists = np.sqrt((free_y - yi)**2 + (free_x - xi)**2)
                    nearest = np.argmin(dists)
                    free_yi, free_xi = free_y[nearest], free_x[nearest]
                    
                    # Push toward nearest free point
                    grad[i, 0] += obstacle_weight * (free_yi/h - y)
                    grad[i, 1] += obstacle_weight * (free_xi/w - x)
            
            # Goal attraction
            goal_y, goal_x = trajectory_norm[-1]
            grad[i, 0] -= 10.0 * (y - goal_y)
            grad[i, 1] -= 10.0 * (x - goal_x)
            
            # Start attraction (decreasing over time)
            start_y, start_x = trajectory_norm[0]
            attract_start = (max_steps - step) / max_steps * 0.1
            grad[i, 0] -= attract_start * (y - start_y)
            grad[i, 1] -= attract_start * (x - start_x)
            
            # Smoothness regularization
            if i > 1:
                # Penalize acceleration (second derivative)
                prev = trajectory_norm[i-1]
                next_p = trajectory_norm[i+1]
                grad[i, 0] += smoothness_weight * 2 * (2*y - prev[0] - next_p[0])
                grad[i, 1] += smoothness_weight * 2 * (2*x - prev[1] - next_p[1])
        
        # Update
        trajectory_norm = trajectory_norm + learning_rate * grad
        trajectory_norm = np.clip(trajectory_norm, 1e-4, 1 - 1e-4)
        
        # Re-fix endpoints
        trajectory_norm[0] = np.array([start_point[0]/h, start_point[1]/w])
        trajectory_norm[-1] = np.array([goal_point[0]/h, goal_point[1]/w])
        
        # Check convergence
        if np.max(np.abs(grad)) < 1e-4:
            break
    
    if return_info:
        # Compute final costs
        costs = {
            'obstacle_violations': 0,
            'smoothness': 0.0,
            'path_length': 0.0,
            'steps': step,
        }
        
        for i in range(n_points):
            yi = int(np.clip(trajectory_norm[i, 0] * h, 0, h - 1))
            xi = int(np.clip(trajectory_norm[i, 1] * w, 0, w - 1))
            if workspace[yi, xi]:
                costs['obstacle_violations'] += 1
        
        # Smoothness
        for i in range(1, n_points - 1):
            accel = trajectory_norm[i+1] - 2*trajectory_norm[i] + trajectory_norm[i-1]
            costs['smoothness'] += np.linalg.norm(accel)
        
        # Path length
        for i in range(1, n_points):
            costs['path_length'] += np.linalg.norm(trajectory_norm[i] - trajectory_norm[i-1])
        
        return trajectory_norm, costs
    
    return trajectory_norm


def compute_travel_time(start_point, goal_point, workspace, speed_field):
    """Compute travel time using FMM."""
    try:
        import skfmm
        zero_set = np.ones_like(workspace, dtype=int)
        zero_set[start_point[0], start_point[1]] = -1
        tt = skfmm.travel_time(zero_set, speed_field, narrow=10, dx=1e-2)
        return tt[goal_point[0], goal_point[1]]
    except:
        # Fallback: euclidean distance in free space
        return np.sqrt((goal_point[0]-start_point[0])**2 + (goal_point[1]-start_point[1])**2)


class CausalPathsDataset(Dataset):
    """
    Dataset for causal trajectory learning with gradient-descent optimized paths.
    """
    
    def __init__(self, workspace, speed_field, max_travel_time=None, n_traj_points=20):
        self.workspace = workspace
        self.speed_field = speed_field
        self.max_travel_time = max_travel_time
        self.n_traj_points = n_traj_points
        
        # Get all free space points
        freespace = np.where(workspace == False)
        self.free_points = np.stack([freespace[0], freespace[1]], axis=1)
        self.n_free = len(self.free_points)
        
        # Cache for trajectory generation
        self._cache = {}
        self._cache_size = 1000
        
        # Sample size
        self.sample_size = 1000000
    
    def __len__(self):
        return self.sample_size
    
    def __getitem__(self, idx):
        # Sample a start point
        start_idx = np.random.randint(0, self.n_free)
        start_point = self.free_points[start_idx].astype(np.float64)
        
        # Sample a goal point (not too close to start)
        for _ in range(100):
            goal_idx = np.random.randint(0, self.n_free)
            goal_point = self.free_points[goal_idx].astype(np.float64)
            if np.linalg.norm(goal_point - start_point) > 10:  # Minimum distance
                break
        
        # Compute travel time
        travel_time = compute_travel_time(
            start_point.astype(np.int64),
            goal_point.astype(np.int64),
            self.workspace,
            self.speed_field
        )
        
        # Generate optimized trajectory using gradient descent
        trajectory_norm, costs = gradient_descent_trajopt(
            start_point,
            goal_point,
            self.workspace,
            self.speed_field,
            n_points=self.n_traj_points,
            return_info=True,
        )
        
        # Normalize coordinates to [0,1]
        h, w = self.workspace.shape
        start_norm = np.array([start_point[0] / h, start_point[1] / w], dtype=np.float32)
        goal_norm = np.array([goal_point[0] / h, goal_point[1] / w], dtype=np.float32)
        
        # Normalize time to [0,1]
        max_time = max(self.max_travel_time, travel_time) if self.max_travel_time else travel_time
        if max_time > 0:
            travel_time_norm = travel_time / max_time
        else:
            travel_time_norm = 1.0
        
        return {
            'start_position': start_norm,
            'goal_position': goal_norm,
            'start_time': np.array([0.0], dtype=np.float32),
            'goal_time': np.array([travel_time_norm], dtype=np.float32),
            'trajectory_positions': trajectory_norm.astype(np.float32),
            'travel_time': np.array([travel_time_norm], dtype=np.float32),
            'trajectory_costs': costs,
        }


def collate_causal_batch(batch):
    """
    Collate function for causal trajectory batching.
    """
    batch_size = len(batch)
    
    start_positions = torch.stack([torch.from_numpy(item['start_position']) for item in batch])
    goal_positions = torch.stack([torch.from_numpy(item['goal_position']) for item in batch])
    start_times = torch.stack([torch.from_numpy(item['start_time']) for item in batch])
    goal_times = torch.stack([torch.from_numpy(item['goal_time']) for item in batch])
    
    # Pad trajectories to same length
    max_seq_len = max(item['trajectory_positions'].shape[0] for item in batch)
    trajectory_list = []
    for item in batch:
        traj = torch.from_numpy(item['trajectory_positions'])
        if traj.size(0) < max_seq_len:
            pad = torch.zeros(max_seq_len - traj.size(0), 2)
            traj = torch.cat([traj, pad], dim=0)
        trajectory_list.append(traj)
    trajectory_positions = torch.stack(trajectory_list)
    
    travel_times = torch.stack([torch.from_numpy(item['travel_time']) for item in batch])
    
    return {
        'start_position': start_positions,
        'goal_position': goal_positions,
        'start_time': start_times,
        'goal_time': goal_times,
        'trajectory_positions': trajectory_positions,
        'travel_time': travel_times,
    }


def speed_field(workspace, max_dist=1, constant=2):
    """Compute speed field from workspace."""
    try:
        import skfmm
        zero_set = np.zeros_like(workspace, dtype=int)
        zero_set[workspace] = -1.0
        zero_set[~workspace] = 1.0
        
        speed = skfmm.distance(zero_set, dx=1e-2)
        speed = np.clip(speed, 0, max_dist)
        speed = speed / max_dist
        speed = speed * constant
        speed[workspace] = 0.01
        return speed
    except ImportError:
        # Fallback: constant speed
        return np.ones_like(workspace, dtype=np.float32) * 2.0
